//! CUDA forward: whole text tower resident on the device (bf16), batches of packed sequences,
//! all projections on cuBLASLt (bf16 x bf16 -> fp32, fp32 accumulate), residual stream fp32.
#![cfg(fta_cuda)]
use crate::model::{Weights, EMBED};
use fta_core::gemm::{Epilogue, GemmLt, GemmSpec, LtHandle, Ty};
use fta_core::stream::{Ctx, Device, Stream};
use fta_core::types::{bf16, sys, Dev};
use std::collections::HashMap;
use std::ffi::c_void;

type P = *const c_void;
type M = *mut c_void;
extern "C" {
    fn eg_embed(ids: *const i32, t: i32, table: P, d: i32, scale: f32, x: *mut f32, xb: M, st: M) -> i32;
    fn eg_rmsnorm(inp: *const f32, rows: i32, d: i32, w: P, eps: f32, prescale: f32, res: *const f32, postmul: f32, out: *mut f32, outb: M, st: M) -> i32;
    fn eg_qkv_prep(qkv: *const f32, pos: *const i32, t: i32, h: i32, kv: i32, hd: i32, qw: P, kw: P, eps: f32, theta: f32, q: M, k: M, v: M, st: M) -> i32;
    fn eg_attn(q: P, k: P, v: P, out: M, tiles: P, ntiles: i32, h: i32, kv: i32, hd: i32, lmax: i32, window: i32, st: M) -> i32;
    fn eg_geglu(gu: *const f32, t: i32, i: i32, out: M, st: M) -> i32;
    fn eg_ple_gate(g: *const f32, ple: *const f32, t: i32, p: i32, nl: i32, layer: i32, out: M, st: M) -> i32;
    fn eg_meanpool(y: *const f32, seqs: P, b: i32, e: i32, out: *mut f32, st: M) -> i32;
}

fn ck(code: i32, what: &str) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("{what}: CUDA error {code}"))
    }
}

/// Owned device allocation.
struct Buf {
    ptr: u64,
    bytes: usize,
}
impl Buf {
    fn new(bytes: usize) -> Result<Buf, String> {
        let mut p = std::ptr::null_mut();
        ck(unsafe { sys::fta_malloc(&mut p, bytes.max(256)) }, "cudaMalloc")?;
        Ok(Buf { ptr: p as u64, bytes })
    }
    fn p(&self) -> P {
        self.ptr as P
    }
    fn m(&self) -> M {
        self.ptr as M
    }
    fn f(&self) -> *mut f32 {
        self.ptr as *mut f32
    }
}
impl Drop for Buf {
    fn drop(&mut self) {
        unsafe { sys::fta_free(self.ptr as M) };
    }
}

struct GLayer {
    wqkv: Buf,
    wo: Buf,
    wgu: Buf,
    wdown: Buf,
    wpg: Buf,
    wpp: Buf,
    n: [Buf; 7], // in, post_attn, pre_ff, post_ff, post_ple, q, k
}

pub struct GpuEncoder {
    ctx: Ctx,
    s: Stream,
    lt: LtHandle,
    plans: HashMap<(usize, usize, usize), GemmLt>,
    cfg: crate::model::Config,
    scalars: Vec<f32>,
    table: Buf,
    layers: Vec<GLayer>,
    ple_w: Buf,
    ple_norm: Buf,
    final_norm: Buf,
    proj: Buf,
    ws: Buf,
    /// activation buffers sized for `cap` tokens
    cap: usize,
    act: Vec<Buf>,
}

pub const MAX_TOKENS_PER_BATCH: usize = 16384;

impl GpuEncoder {
    pub fn new(w: &Weights) -> Result<GpuEncoder, String> {
        let ctx = Ctx::new(Device::Cuda(0)).map_err(|e| e.0)?;
        let s = ctx.stream("embed").map_err(|e| e.0)?;
        let lt = LtHandle::new(&ctx).map_err(|e| e.0)?;
        let up = |v: &[u16]| -> Result<Buf, String> {
            let b = Buf::new(v.len() * 2)?;
            let d: Dev<bf16> = unsafe { Dev::from_raw(b.ptr, v.len()) };
            // bf16 is repr(transparent) over u16
            let vb: &[bf16] = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const bf16, v.len()) };
            ctx.upload(&s, d, vb).map_err(|e| e.0)?;
            ctx.sync().map_err(|e| e.0)?;
            Ok(b)
        };
        let (table_bits, _) = w.st.bf16(EMBED)?;
        let table = up(&table_bits)?;
        drop(table_bits);
        let mut layers = Vec::new();
        for l in &w.layers {
            layers.push(GLayer {
                wqkv: up(&l.wqkv)?,
                wo: up(&l.wo)?,
                wgu: up(&l.wgu)?,
                wdown: up(&l.wdown)?,
                wpg: up(&l.wpg)?,
                wpp: up(&l.wpp)?,
                n: [up(&l.n_in)?, up(&l.n_post_attn)?, up(&l.n_pre_ff)?, up(&l.n_post_ff)?, up(&l.n_post_ple)?, up(&l.n_q)?, up(&l.n_k)?],
            });
        }
        Ok(GpuEncoder {
            plans: HashMap::new(),
            cfg: w.cfg.clone(),
            scalars: w.layers.iter().map(|l| l.scalar).collect(),
            table,
            layers,
            ple_w: up(&w.ple_w)?,
            ple_norm: up(&w.ple_norm)?,
            final_norm: up(&w.final_norm)?,
            proj: up(&w.proj)?,
            ws: Buf::new(32 << 20)?,
            cap: 0,
            act: Vec::new(),
            ctx,
            s,
            lt,
        })
    }

    pub fn device_name(&self) -> String {
        self.ctx.describe()
    }

    /// D[m][n] = A[m][k] . W[n][k]^T  (bf16 in, f32 out)
    fn gemm(&mut self, m: usize, n: usize, k: usize, a: P, w: P, d: *mut f32) -> Result<(), String> {
        if !self.plans.contains_key(&(m, n, k)) {
            let spec = GemmSpec::bf16(m, n, k, true, Ty::F32, Epilogue::Default);
            let plan = GemmLt::plan(&self.ctx, &self.lt, spec, None, None).map_err(|e| e.0)?;
            self.plans.insert((m, n, k), plan);
        }
        let plan = &self.plans[&(m, n, k)];
        let ws: Dev<u8> = unsafe { Dev::from_raw(self.ws.ptr, self.ws.bytes) };
        plan.run(&self.ctx, &self.lt, &self.s, 1.0, a as u64, w as u64, 0.0, d as u64, d as u64, None, ws).map_err(|e| e.0)
    }

    fn ensure(&mut self, tp: usize) -> Result<(), String> {
        if tp <= self.cap {
            return Ok(());
        }
        let c = &self.cfg;
        let maxq = c.layer.iter().map(|l| c.heads * l.1).max().unwrap();
        let maxqkv = c.layer.iter().map(|l| (c.heads + 2 * l.2) * l.1).max().unwrap();
        let maxkv = c.layer.iter().map(|l| l.2 * l.1).max().unwrap();
        let sizes = [
            tp * c.hidden * 4,                  // 0 x f32
            tp * c.hidden * 2,                  // 1 xb bf16
            tp * c.layers * c.ple_dim * 4,      // 2 ple f32
            tp * maxqkv.max(2 * c.inter) * 4,   // 3 big f32 scratch (qkv / gate-up / proj out)
            tp * maxq * 2,                      // 4 q bf16
            tp * maxkv * 2,                     // 5 k bf16
            tp * maxkv * 2,                     // 6 v bf16
            tp * maxq.max(c.inter) * 2,         // 7 att / act bf16
            tp * c.hidden.max(c.out_dim) * 4,   // 8 small f32 scratch
        ];
        self.act.clear();
        for s in sizes {
            self.act.push(Buf::new(s)?);
        }
        self.cap = tp;
        Ok(())
    }

    /// Embed tokenized sequences (each <= 512 tokens incl. bos/eos), batched by token budget.
    pub fn embed(&mut self, seqs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>, String> {
        let mut order: Vec<usize> = (0..seqs.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(seqs[i].len()));
        let mut out = vec![Vec::new(); seqs.len()];
        let mut i = 0;
        while i < order.len() {
            let mut j = i;
            let mut tok = 0;
            while j < order.len() && tok + seqs[order[j]].len() <= MAX_TOKENS_PER_BATCH {
                tok += seqs[order[j]].len();
                j += 1;
            }
            let batch: Vec<&[u32]> = order[i..j].iter().map(|&k| seqs[k].as_slice()).collect();
            let embs = self.embed_batch(&batch)?;
            for (bi, &k) in order[i..j].iter().enumerate() {
                out[k] = embs[bi].clone();
            }
            i = j;
        }
        Ok(out)
    }

    fn embed_batch(&mut self, seqs: &[&[u32]]) -> Result<Vec<Vec<f32>>, String> {
        let c = self.cfg.clone();
        let t: usize = seqs.iter().map(|s| s.len()).sum();
        let tp = t.div_ceil(256) * 256;
        self.ensure(tp)?;
        let (d, p, nl, h) = (c.hidden, c.ple_dim, c.layers, c.heads);
        // host-side index data
        let mut ids = vec![0i32; tp];
        let mut pos = vec![0i32; tp];
        let mut sq: Vec<i32> = Vec::new();
        let mut tiles: Vec<i32> = Vec::new();
        let mut lmax = 0;
        let mut o = 0;
        for s in seqs {
            for (k, &id) in s.iter().enumerate() {
                ids[o + k] = id as i32;
                pos[o + k] = k as i32;
            }
            sq.extend([o as i32, s.len() as i32]);
            let mut q0 = 0;
            while q0 < s.len() {
                tiles.extend([o as i32, s.len() as i32, q0 as i32, 0]);
                q0 += 8;
            }
            lmax = lmax.max(s.len());
            o += s.len();
        }
        let ib = Buf::new(tp * 4)?;
        let pb = Buf::new(tp * 4)?;
        let sb = Buf::new(sq.len() * 4)?;
        let tb = Buf::new(tiles.len() * 4)?;
        for (b, v) in [(&ib, &ids), (&pb, &pos), (&sb, &sq), (&tb, &tiles)] {
            let dv: Dev<i32> = unsafe { Dev::from_raw(b.ptr, v.len()) };
            self.ctx.upload(&self.s, dv, v).map_err(|e| e.0)?;
        }
        let st = self.s.raw();
        let a: Vec<(u64, M, P, *mut f32)> = self.act.iter().map(|b| (b.ptr, b.m(), b.p(), b.f())).collect();
        let (x, xb, ple, big, q, k, v, att, small) = (a[0].3, a[1].1, a[2].3, a[3].3, a[4].1, a[5].1, a[6].1, a[7].1, a[8].3);
        let (tpi, di) = (tp as i32, d as i32);
        unsafe {
            ck(eg_embed(ib.p() as *const i32, tpi, self.table.p(), di, (d as f32).sqrt(), x, xb, st), "embed")?;
        }
        // per-layer inputs: [tp, nl*p] -> scale, rmsnorm per p-slice
        let plew = self.ple_w.p();
        self.gemm(tp, nl * p, d, xb, plew, ple)?;
        unsafe { ck(eg_rmsnorm(ple, (tp * nl) as i32, p as i32, self.ple_norm.p(), c.eps, (d as f32).powf(-0.5), std::ptr::null(), 1.0, ple, std::ptr::null_mut(), st), "ple norm")? };
        for li in 0..nl {
            let (full, hd, kv, theta) = c.layer[li];
            let (wqkv, wo, wgu, wdown, wpg, wpp) = {
                let l = &self.layers[li];
                (l.wqkv.p(), l.wo.p(), l.wgu.p(), l.wdown.p(), l.wpg.p(), l.wpp.p())
            };
            let n: Vec<P> = self.layers[li].n.iter().map(|b| b.p()).collect();
            let null_f = std::ptr::null::<f32>();
            let null_m = std::ptr::null_mut::<c_void>();
            // attention block
            unsafe { ck(eg_rmsnorm(x, tpi, di, n[0], c.eps, 1.0, null_f, 1.0, std::ptr::null_mut(), xb, st), "in norm")? };
            self.gemm(tp, (h + 2 * kv) * hd, d, xb, wqkv, big)?;
            unsafe {
                ck(eg_qkv_prep(big, pb.p() as *const i32, tpi, h as i32, kv as i32, hd as i32, n[5], n[6], c.eps, theta, q, k, v, st), "qkv prep")?;
                let win = if full { -1 } else { c.sliding_window };
                ck(eg_attn(q, k, v, att, tb.p(), (tiles.len() / 4) as i32, h as i32, kv as i32, hd as i32, lmax as i32, win, st), "attn")?;
            }
            self.gemm(tp, d, h * hd, att, wo, small)?;
            unsafe { ck(eg_rmsnorm(small, tpi, di, n[1], c.eps, 1.0, x, 1.0, x, null_m, st), "post attn")? };
            // mlp
            unsafe { ck(eg_rmsnorm(x, tpi, di, n[2], c.eps, 1.0, null_f, 1.0, std::ptr::null_mut(), xb, st), "pre ff")? };
            self.gemm(tp, 2 * c.inter, d, xb, wgu, big)?;
            unsafe { ck(eg_geglu(big, tpi, c.inter as i32, att, st), "geglu")? };
            self.gemm(tp, d, c.inter, att, wdown, small)?;
            unsafe { ck(eg_rmsnorm(small, tpi, di, n[3], c.eps, 1.0, x, 1.0, x, xb, st), "post ff")? };
            // per-layer-input block (xb = bf16(x) from the previous kernel)
            self.gemm(tp, p, d, xb, wpg, big)?;
            unsafe { ck(eg_ple_gate(big, ple, tpi, p as i32, nl as i32, li as i32, att, st), "ple gate")? };
            self.gemm(tp, d, p, att, wpp, small)?;
            unsafe { ck(eg_rmsnorm(small, tpi, di, n[4], c.eps, 1.0, x, self.scalars[li], x, null_m, st), "post ple")? };
        }
        unsafe { ck(eg_rmsnorm(x, tpi, di, self.final_norm.p(), c.eps, 1.0, std::ptr::null(), 1.0, std::ptr::null_mut(), xb, st), "final norm")? };
        let projw = self.proj.p();
        self.gemm(tp, c.out_dim, d, xb, projw, big)?;
        let pooled = Buf::new(seqs.len() * c.out_dim * 4)?;
        unsafe { ck(eg_meanpool(big, sb.p(), seqs.len() as i32, c.out_dim as i32, pooled.f(), st), "pool")? };
        let dv: Dev<f32> = unsafe { Dev::from_raw(pooled.ptr, seqs.len() * c.out_dim) };
        let host = self.ctx.download(&self.s, dv).map_err(|e| e.0)?;
        self.s.sync().map_err(|e| e.0)?;
        let _ = a[0].0;
        Ok(host
            .chunks(c.out_dim)
            .map(|r| {
                let mut e = r.to_vec();
                crate::l2norm(&mut e);
                e
            })
            .collect())
    }
}
