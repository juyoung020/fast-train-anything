//! fused_adamw + muon parts (device side `kernels/optim.cu`). (A3)
//!
//! [`FusedAdamW::step`] is one kernel over the flat fp32 buffers: global grad norm (deterministic
//! per-block partials, software grid barrier), clip, non-finite skip, AdamW with decoupled weight
//! decay and bias correction, the bf16 weight copy the next forward reads, and grad zeroing. lr,
//! step, schedule and the last norm live in a device struct ([`AdamHyper`]) in the arena, so the
//! captured graph always reads current values. [`Muon`] orthogonalises 2-D matrices with
//! Newton-Schulz on bf16 tensor cores (gemm_lt).
use crate::gemm::{Epilogue, GemmLt, GemmSpec, LtHandle, Ty};
use crate::reduce;
use crate::stream::{Ctx, Stream};
use crate::types::*;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AdamHyper {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub wd: f32,
    /// <= 0: no clipping
    pub max_norm: f32,
    /// gradient unscale factor (1 = none)
    pub grad_scale: f32,
    /// out: pre-clip global grad norm of the last step
    pub last_norm: f32,
    /// completed steps
    pub step: u64,
    /// > 0: lr_t = lr * max(0, 1 - step/anneal)
    pub anneal: u64,
    pub skip_nonfinite: u32,
    pub skipped: u32,
    pub bar_count: u32,
    pub bar_gen: u32,
}
unsafe impl Pod for AdamHyper {
    const DTYPE: DType = DType::U8;
}
impl AdamHyper {
    pub fn new(lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32, max_norm: f32) -> AdamHyper {
        AdamHyper { lr, beta1, beta2, eps, wd, max_norm, grad_scale: 1.0, skip_nonfinite: 1, ..Default::default() }
    }
}

#[cfg(fta_cuda)]
extern "C" {
    fn fta_adamw_grid(sms: i32) -> i32;
    fn fta_adamw(p: *mut f32, g: *mut f32, m: *mut f32, v: *mut f32, pq: *mut std::ffi::c_void, n: usize, hyper: *mut std::ffi::c_void, partials: *mut f32, grid: i32, ctl: *mut std::ffi::c_void, s: *mut std::ffi::c_void) -> i32;
    fn fta_to_bf16(x: *const f32, y: *mut std::ffi::c_void, n: usize, s: *mut std::ffi::c_void) -> i32;
    fn fta_muon_momentum(g: *const f32, buf: *mut f32, u: *mut f32, rows: i32, cols: i32, mu: f32, nesterov: i32, s: *mut std::ffi::c_void) -> i32;
    fn fta_muon_stage(g: *const f32, buf: *const f32, x: *mut std::ffi::c_void, rows: i32, cols: i32, mu: f32, nesterov: i32, sumsq: *const f32, trans: i32, s: *mut std::ffi::c_void) -> i32;
    fn fta_muon_post(p: *mut f32, g: *mut f32, o: *const std::ffi::c_void, rows: i32, cols: i32, lr: f32, wd: f32, scale: f32, trans: i32, pq: *mut std::ffi::c_void, s: *mut std::ffi::c_void) -> i32;
}

/// fp32 -> bf16 cast (initial weight copy; afterwards the optimizer writes it).
pub fn to_bf16(ctx: &Ctx, s: &Stream, x: Dev<f32>, y: Dev<bf16>) -> Res<()> {
    if ctx.is_cpu() {
        let (xv, yv) = unsafe { (x.host(), y.host_mut()) };
        for (a, b) in yv.iter_mut().zip(xv) {
            *a = bf16::from_f32(*b);
        }
        return Ok(());
    }
    #[cfg(fta_cuda)]
    ck(unsafe { fta_to_bf16(x.ptr as *const f32, y.raw(), x.len, s.raw()) }, "to_bf16")?;
    let _ = s;
    Ok(())
}

pub struct FusedAdamW {
    pub n: usize,
    pub grid: usize,
}
impl FusedAdamW {
    /// `n` = flat parameter count. Grid = co-resident blocks (required by the grid barrier).
    pub fn new(ctx: &Ctx, n: usize) -> FusedAdamW {
        #[cfg(fta_cuda)]
        if ctx.is_cuda() {
            let g = unsafe { fta_adamw_grid(ctx.info.sm_count) } as usize;
            return FusedAdamW { n, grid: g.min(n.div_ceil(1024)).max(1) };
        }
        let _ = ctx;
        FusedAdamW { n, grid: 1 }
    }
    /// fp32 partials needed (arena slot).
    pub fn ws_len(&self) -> usize {
        self.grid.max(1)
    }
    /// One update. `pq` (bf16 copy) optional; `ctl` gets the non-finite flag.
    #[allow(clippy::too_many_arguments)]
    pub fn step(&self, ctx: &Ctx, s: &Stream, p: Dev<f32>, g: Dev<f32>, m: Dev<f32>, v: Dev<f32>, pq: Option<Dev<bf16>>, hyper: Dev<AdamHyper>, ws: Dev<f32>, ctl: Option<Dev<StepCtl>>) -> Res<()> {
        assert!(p.len >= self.n && g.len >= self.n && m.len >= self.n && v.len >= self.n && ws.len >= self.ws_len());
        if ctx.is_cpu() {
            let h = unsafe { &mut hyper.host_mut()[0] };
            let pqv = pq.map(|d| unsafe { d.host_mut() });
            let nf = unsafe { adamw_cpu(&mut p.host_mut()[..self.n], &mut g.host_mut()[..self.n], &mut m.host_mut()[..self.n], &mut v.host_mut()[..self.n], pqv, h) };
            if let (true, Some(c)) = (nf, ctl) {
                unsafe { c.host_mut()[0].nonfinite = 1 };
            }
            return Ok(());
        }
        crate::guard::note(crate::guard::Kind::Launch);
        #[cfg(fta_cuda)]
        ck(
            unsafe { fta_adamw(p.ptr as *mut f32, g.ptr as *mut f32, m.ptr as *mut f32, v.ptr as *mut f32, pq.map(|d| d.raw()).unwrap_or(std::ptr::null_mut()), self.n, hyper.raw(), ws.ptr as *mut f32, self.grid as i32, ctl.map(|c| c.raw()).unwrap_or(std::ptr::null_mut()), s.raw()) },
            "fused_adamw",
        )?;
        let _ = (s, pq, ctl);
        Ok(())
    }
}

/// CPU reference (same formula and operation order; f64 norm). Returns true when skipped.
pub fn adamw_cpu(p: &mut [f32], g: &mut [f32], m: &mut [f32], v: &mut [f32], mut pq: Option<&mut [bf16]>, h: &mut AdamHyper) -> bool {
    let gs = h.grad_scale;
    let norm = (g.iter().map(|&x| ((x * gs) as f64).powi(2)).sum::<f64>()).sqrt() as f32;
    h.last_norm = norm;
    if !norm.is_finite() && h.skip_nonfinite != 0 {
        h.skipped += 1;
        g.fill(0.0);
        return true;
    }
    let clip = if h.max_norm > 0.0 && norm > h.max_norm { h.max_norm / (norm + 1e-6) } else { 1.0 };
    let mut lr = h.lr;
    if h.anneal > 0 {
        lr *= (1.0 - h.step as f32 / h.anneal as f32).max(0.0);
    }
    let t = (h.step + 1) as f32;
    let (b1, b2) = (h.beta1, h.beta2);
    let (bc1, bc2) = (1.0 - b1.powf(t), 1.0 - b2.powf(t));
    let (step_size, ibc2s, decay) = (lr / bc1, 1.0 / bc2.sqrt(), 1.0 - lr * h.wd);
    for i in 0..p.len() {
        let gi = g[i] * (gs * clip);
        m[i] = b1 * m[i] + (1.0 - b1) * gi;
        v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
        p[i] = p[i] * decay - step_size * m[i] / (v[i].sqrt() * ibc2s + h.eps);
        g[i] = 0.0;
        if let Some(q) = pq.as_deref_mut() {
            q[i] = bf16::from_f32(p[i]);
        }
    }
    h.step += 1;
    false
}

/// Newton-Schulz coefficient sets (planner copies the reference's set).
pub mod ns {
    /// Keller Jordan's quintic (a, b, c), the same for every iteration.
    pub const QUINTIC: (f32, f32, f32) = (3.4445, -4.7750, 2.0315);
    pub fn quintic(iters: usize) -> Vec<(f32, f32, f32)> {
        vec![QUINTIC; iters]
    }
}

/// Per-matrix lr scaling (match the reference).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MuonScale {
    None,
    /// max(1, rows/cols)^0.5
    Keller,
    /// 0.2 * sqrt(max(rows, cols))
    Moonlight,
}

/// One 2-D parameter matrix inside the flat buffer (row-major).
#[derive(Clone, Copy, Debug)]
pub struct MuonMat {
    pub offset: usize,
    pub rows: usize,
    pub cols: usize,
}

/// Scratch for Muon (arena slots; sizes from [`Muon::scratch_len`]).
#[derive(Clone, Copy)]
pub struct MuonScratch {
    /// fp32, max matrix elements
    pub u: Dev<f32>,
    /// fp32 [1]
    pub sumsq: Dev<f32>,
    /// fp32, reduce::workspace_len(max elements)
    pub red_ws: Dev<f32>,
    /// bf16, max matrix elements (x, x2); max s*s (a, b)
    pub x: Dev<bf16>,
    pub x2: Dev<bf16>,
    pub a: Dev<bf16>,
    pub b: Dev<bf16>,
    pub lt_ws: Dev<u8>,
}

pub struct Muon {
    pub mats: Vec<MuonMat>,
    pub coeffs: Vec<(f32, f32, f32)>,
    pub mu: f32,
    pub nesterov: bool,
    pub lr: f32,
    pub wd: f32,
    pub scale: MuonScale,
    plans: Vec<[GemmLt; 3]>,
}

impl Muon {
    #[allow(clippy::too_many_arguments)]
    pub fn new(ctx: &Ctx, h: &LtHandle, mats: Vec<MuonMat>, coeffs: Vec<(f32, f32, f32)>, mu: f32, nesterov: bool, lr: f32, wd: f32, scale: MuonScale) -> Res<Muon> {
        let mut plans = vec![];
        for mm in &mats {
            let (s, l) = (mm.rows.min(mm.cols), mm.rows.max(mm.cols));
            // X: s x l. A = X X^T (s x s); B = c*A*A + b*A; X' = B X + a X  (Gram side = min dim)
            plans.push([
                GemmLt::plan(ctx, h, GemmSpec::bf16(s, s, l, true, Ty::Bf16, Epilogue::Default), None, None)?,
                GemmLt::plan(ctx, h, GemmSpec::bf16(s, s, s, false, Ty::Bf16, Epilogue::Default), None, None)?,
                GemmLt::plan(ctx, h, GemmSpec::bf16(s, l, s, false, Ty::Bf16, Epilogue::Default), None, None)?,
            ]);
        }
        Ok(Muon { mats, coeffs, mu, nesterov, lr, wd, scale, plans })
    }
    /// (max matrix elements, max s*s)
    pub fn scratch_len(&self) -> (usize, usize) {
        let e = self.mats.iter().map(|m| m.rows * m.cols).max().unwrap_or(0);
        let s = self.mats.iter().map(|m| m.rows.min(m.cols).pow(2)).max().unwrap_or(0);
        (e, s)
    }
    pub fn lr_scale(&self, m: &MuonMat) -> f32 {
        match self.scale {
            MuonScale::None => 1.0,
            MuonScale::Keller => ((m.rows as f32 / m.cols as f32).max(1.0)).sqrt(),
            MuonScale::Moonlight => 0.2 * (m.rows.max(m.cols) as f32).sqrt(),
        }
    }
    /// Momentum (+nesterov), Frobenius normalise, NS iterations on tensor cores, decoupled weight
    /// decay and the scaled update; grads zeroed; bf16 copy written.
    #[allow(clippy::too_many_arguments)]
    pub fn step(&self, ctx: &Ctx, h: &LtHandle, s: &Stream, p: Dev<f32>, g: Dev<f32>, mom: Dev<f32>, pq: Option<Dev<bf16>>, sc: &MuonScratch) -> Res<()> {
        if ctx.is_cpu() {
            let (pv, gv, mv) = unsafe { (p.host_mut(), g.host_mut(), mom.host_mut()) };
            let mut pqv = pq.map(|d| unsafe { d.host_mut() });
            for m in &self.mats {
                let r = m.offset..m.offset + m.rows * m.cols;
                muon_cpu(&mut pv[r.clone()], &mut gv[r.clone()], &mut mv[r.clone()], m.rows, m.cols, &self.coeffs, self.mu, self.nesterov, self.lr, self.wd, self.lr_scale(m));
                if let Some(q) = pqv.as_deref_mut() {
                    for i in r {
                        q[i] = bf16::from_f32(pv[i]);
                    }
                }
            }
            return Ok(());
        }
        #[cfg(fta_cuda)]
        for (mi, m) in self.mats.iter().enumerate() {
            let n = m.rows * m.cols;
            let (gp, bp) = (g.slice(m.offset, n), mom.slice(m.offset, n));
            let trans = m.rows > m.cols;
            ck(unsafe { fta_muon_momentum(gp.ptr as *const f32, bp.ptr as *mut f32, sc.u.ptr as *mut f32, m.rows as i32, m.cols as i32, self.mu, self.nesterov as i32, s.raw()) }, "muon momentum")?;
            reduce::reduce(ctx, s, reduce::Op::SumSq, sc.u.slice(0, n), Dev::null(), sc.sumsq, sc.red_ws, true)?;
            ck(unsafe { fta_muon_stage(gp.ptr as *const f32, bp.ptr as *const f32, sc.x.raw(), m.rows as i32, m.cols as i32, self.mu, self.nesterov as i32, sc.sumsq.ptr as *const f32, trans as i32, s.raw()) }, "muon stage")?;
            let (mut x, mut x2) = (sc.x, sc.x2);
            let pl = &self.plans[mi];
            for &(a, b, c) in &self.coeffs {
                pl[0].run(ctx, h, s, 1.0, x.ptr, x.ptr, 0.0, sc.a.ptr, sc.a.ptr, None, sc.lt_ws)?;
                pl[1].run(ctx, h, s, c, sc.a.ptr, sc.a.ptr, b, sc.a.ptr, sc.b.ptr, None, sc.lt_ws)?;
                pl[2].run(ctx, h, s, 1.0, sc.b.ptr, x.ptr, a, x.ptr, x2.ptr, None, sc.lt_ws)?;
                std::mem::swap(&mut x, &mut x2);
            }
            let pp = p.slice(m.offset, n);
            let pqp = pq.map(|d| d.slice(m.offset, n).raw()).unwrap_or(std::ptr::null_mut());
            ck(unsafe { fta_muon_post(pp.ptr as *mut f32, gp.ptr as *mut f32, x.raw(), m.rows as i32, m.cols as i32, self.lr, self.wd, self.lr_scale(m), trans as i32, pqp, s.raw()) }, "muon post")?;
        }
        let _ = (h, s, p, g, mom, pq, sc);
        Ok(())
    }
}

/// CPU reference for one matrix (bf16 rounding at the same points as the device).
#[allow(clippy::too_many_arguments)]
pub fn muon_cpu(p: &mut [f32], g: &mut [f32], buf: &mut [f32], rows: usize, cols: usize, coeffs: &[(f32, f32, f32)], mu: f32, nesterov: bool, lr: f32, wd: f32, scale: f32) {
    let n = rows * cols;
    for i in 0..n {
        buf[i] = mu * buf[i] + g[i];
    }
    let u: Vec<f32> = (0..n).map(|i| if nesterov { g[i] + mu * buf[i] } else { buf[i] }).collect();
    let inv = 1.0 / ((u.iter().map(|&x| (x as f64).powi(2)).sum::<f64>()).sqrt() as f32 + 1e-7);
    let trans = rows > cols;
    let (s, l) = (rows.min(cols), rows.max(cols));
    let mut x = vec![0f32; n];
    for r in 0..rows {
        for c in 0..cols {
            let q = rbf(u[r * cols + c] * inv);
            if trans {
                x[c * rows + r] = q
            } else {
                x[r * cols + c] = q
            }
        }
    }
    let mm = |a: &[f32], b: &[f32], m: usize, k: usize, nn: usize, bt: bool| -> Vec<f32> {
        let mut o = vec![0f32; m * nn];
        for i in 0..m {
            for j in 0..nn {
                let mut acc = 0f32;
                for q in 0..k {
                    acc += a[i * k + q] * if bt { b[j * k + q] } else { b[q * nn + j] };
                }
                o[i * nn + j] = acc;
            }
        }
        o
    };
    for &(a, b, c) in coeffs {
        let am: Vec<f32> = mm(&x, &x, s, l, s, true).into_iter().map(rbf).collect();
        let aa = mm(&am, &am, s, s, s, false);
        let bm: Vec<f32> = (0..s * s).map(|i| rbf(c * aa[i] + b * am[i])).collect();
        let bx = mm(&bm, &x, s, s, l, false);
        x = (0..s * l).map(|i| rbf(bx[i] + a * x[i])).collect();
    }
    for r in 0..rows {
        for c in 0..cols {
            let i = r * cols + c;
            let o = if trans { x[c * rows + r] } else { x[i] };
            p[i] = p[i] * (1.0 - lr * wd) - lr * scale * o;
            g[i] = 0.0;
        }
    }
}
