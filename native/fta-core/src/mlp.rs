//! fused_mlp part (+ smem_pages budget check): small MLP forward/backward with all layers in one
//! kernel (device side `kernels/fused_mlp.cuh`, `kernels/mlp.cu`). bf16 tensor-core MMA (WMMA)
//! with fp32 accumulation, fp32 bias and fp32 output head, optional fused observation
//! normalisation, packed weight layout shared with `optim::FusedAdamW` (which writes the bf16 copy
//! once per optimizer step). Backward: per-block partials + fixed-order column sum into the fp32
//! flat grad (`grad +=`, deterministic). Shapes beyond the smem budget are refused by
//! [`FusedMlp::new`] with the reason (use `gemm::GemmLt` per layer then). (A3)
use crate::stream::{Ctx, Stream};
use crate::types::*;

pub const MAXL: usize = 8;
pub const BM: usize = 32;
const PAD_H: usize = 8;
const PAD_Z: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Identity = 0,
    Tanh = 1,
    Relu = 2,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MlpDesc {
    pub nl: i32,
    pub in_dim: i32,
    pub out_dim: i32,
    pub pdim: [i32; MAXL + 1],
    pub woff: [i32; MAXL],
    pub boff: [i32; MAXL],
    pub soff: [i32; MAXL],
    pub act: i32,
    pub maxw: i32,
    pub param_len: i32,
}

#[cfg(fta_cuda)]
extern "C" {
    fn fta_mlp_forward(d: *const MlpDesc, wq: *const u16, p32: *const f32, x: *const f32, b: i32, nmean: *const f32, ninv: *const f32, out: *mut f32, ld_out: i32, save: *mut u16, s: *mut std::ffi::c_void) -> i32;
    fn fta_mlp_backward(d: *const MlpDesc, wq: *const u16, save: *const u16, dout: *const f32, ld_dout: i32, b: i32, ws: *mut f32, grad: *mut f32, dx: *mut f32, ninv: *const f32, s: *mut std::ffi::c_void) -> i32;
}

/// Shared-memory bytes the fused kernel needs for padded width `maxw` (smem_pages budget).
pub fn smem_bytes(maxw: usize) -> usize {
    2 * BM * (maxw + PAD_H) * 2 + BM * (maxw + PAD_Z) * 4
}

#[derive(Clone, Debug)]
pub struct FusedMlp {
    pub dims: Vec<usize>,
    pub act: Act,
    pub batch_cap: usize,
    pub desc: MlpDesc,
}

fn p16(n: usize) -> usize {
    n.div_ceil(16) * 16
}

impl FusedMlp {
    /// `dims = [in, h1, .., out]`. Policy and value heads concatenated into one output layer is
    /// the intended use (out = n_actions + 1, one GEMM). `batch_cap` = largest batch.
    pub fn new(ctx: &Ctx, dims: &[usize], act: Act, batch_cap: usize) -> Res<FusedMlp> {
        let nl = dims.len().saturating_sub(1);
        if nl == 0 || nl > MAXL {
            crate::fta_bail!("fused_mlp: {nl} layers (1..={MAXL} supported)");
        }
        let pd: Vec<usize> = dims.iter().map(|&d| p16(d)).collect();
        let maxw = *pd.iter().max().unwrap();
        let need = smem_bytes(maxw);
        let limit = if ctx.is_cuda() { ctx.info.smem_per_block_optin as usize } else { 99 * 1024 };
        if need > limit {
            crate::fta_bail!("fused_mlp: width {maxw} needs {need} B smem > {limit} B on this device; use gemm::GemmLt per layer for this net");
        }
        let mut d = MlpDesc { nl: nl as i32, in_dim: dims[0] as i32, out_dim: dims[nl] as i32, act: act as i32, maxw: maxw as i32, ..Default::default() };
        let (mut off, mut soff) = (0usize, 0usize);
        for l in 0..nl {
            d.woff[l] = off as i32;
            off += pd[l + 1] * pd[l];
            d.boff[l] = off as i32;
            off += pd[l + 1];
            d.soff[l] = soff as i32;
            soff += batch_cap * pd[l];
        }
        for (i, &p) in pd.iter().enumerate() {
            d.pdim[i] = p as i32;
        }
        d.param_len = off as i32;
        Ok(FusedMlp { dims: dims.to_vec(), act, batch_cap, desc: d })
    }
    pub fn param_len(&self) -> usize {
        self.desc.param_len as usize
    }
    /// bf16 elements of saved activations at `batch_cap`.
    pub fn saved_len(&self) -> usize {
        (0..self.dims.len() - 1).map(|l| self.batch_cap * self.desc.pdim[l] as usize).sum()
    }
    /// fp32 workspace for backward at batch `b`.
    pub fn ws_len(&self, b: usize) -> usize {
        b.div_ceil(BM).max(1) * self.param_len()
    }
    /// Pack per-layer `(W[out][in] row-major, b[out])` into the padded flat layout.
    pub fn pack(&self, layers: &[(Vec<f32>, Vec<f32>)]) -> Vec<f32> {
        let mut p = vec![0f32; self.param_len()];
        for (l, (w, b)) in layers.iter().enumerate() {
            let (i, o) = (self.dims[l], self.dims[l + 1]);
            let k = self.desc.pdim[l] as usize;
            for r in 0..o {
                for c in 0..i {
                    p[self.desc.woff[l] as usize + r * k + c] = w[r * i + c];
                }
                p[self.desc.boff[l] as usize + r] = b[r];
            }
        }
        p
    }
    /// Inverse of [`FusedMlp::pack`] (also unpacks gradients).
    pub fn unpack(&self, p: &[f32]) -> Vec<(Vec<f32>, Vec<f32>)> {
        (0..self.dims.len() - 1)
            .map(|l| {
                let (i, o, k) = (self.dims[l], self.dims[l + 1], self.desc.pdim[l] as usize);
                let w = (0..o * i).map(|j| p[self.desc.woff[l] as usize + (j / i) * k + j % i]).collect();
                let b = (0..o).map(|r| p[self.desc.boff[l] as usize + r]).collect();
                (w, b)
            })
            .collect()
    }

    /// `out[b][..out_dim]` (row stride `ld_out`) for `batch` rows of `x[b][in]`. `save = None`:
    /// inference (nothing saved); `Some`: training forward saving each layer's bf16 input.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&self, ctx: &Ctx, s: &Stream, wq: Dev<bf16>, p32: Dev<f32>, x: Dev<f32>, batch: usize, norm: Option<(Dev<f32>, Dev<f32>)>, out: Dev<f32>, ld_out: usize, save: Option<Dev<bf16>>) -> Res<()> {
        assert!(batch <= self.batch_cap || save.is_none(), "fused_mlp: batch {batch} > batch_cap {}", self.batch_cap);
        let nout = self.dims[self.dims.len() - 1];
        assert!(x.len >= batch * self.dims[0] && (batch == 0 || out.len >= (batch - 1) * ld_out + nout));
        if ctx.is_cpu() {
            let nm = norm.map(|(m, i)| unsafe { (m.host(), i.host()) });
            let (o, sv) = self.forward_cpu_full(unsafe { p32.host() }, unsafe { &x.host()[..batch * self.dims[0]] }, batch, nm, true);
            let od = unsafe { out.host_mut() };
            for b in 0..batch {
                od[b * ld_out..b * ld_out + nout].copy_from_slice(&o[b * nout..(b + 1) * nout]);
            }
            if let Some(sd) = save {
                let sd = unsafe { sd.host_mut() };
                for (l, layer) in sv.iter().enumerate() {
                    let base = self.desc.soff[l] as usize;
                    for (j, &v) in layer.iter().enumerate() {
                        sd[base + j] = bf16::from_f32(v);
                    }
                }
            }
            return Ok(());
        }
        crate::guard::note(crate::guard::Kind::Launch);
        #[cfg(fta_cuda)]
        {
            let (nm, ni) = norm.map(|(m, i)| (m.ptr as *const f32, i.ptr as *const f32)).unwrap_or((std::ptr::null(), std::ptr::null()));
            let sp = save.map(|d| d.ptr as *mut u16).unwrap_or(std::ptr::null_mut());
            ck(unsafe { fta_mlp_forward(&self.desc, wq.ptr as *const u16, p32.ptr as *const f32, x.ptr as *const f32, batch as i32, nm, ni, out.ptr as *mut f32, ld_out as i32, sp, s.raw()) }, "fused_mlp forward")?;
        }
        let _ = (s, wq);
        Ok(())
    }

    /// `grad += dL/dparams` for `dout[b][..out_dim]` (stride `ld_dout`); optional `dx` = dL/dx_raw.
    /// `x`/`p32`/`norm` are used by the CPU path only (the device reads the saved activations).
    #[allow(clippy::too_many_arguments)]
    pub fn backward(&self, ctx: &Ctx, s: &Stream, wq: Dev<bf16>, p32: Dev<f32>, x: Dev<f32>, norm: Option<(Dev<f32>, Dev<f32>)>, save: Dev<bf16>, dout: Dev<f32>, ld_dout: usize, batch: usize, grad: Dev<f32>, ws: Dev<f32>, dx: Option<Dev<f32>>) -> Res<()> {
        assert!(batch <= self.batch_cap && ws.len >= self.ws_len(batch) && grad.len >= self.param_len());
        if ctx.is_cpu() {
            let nm = norm.map(|(m, i)| unsafe { (m.host(), i.host()) });
            let n = self.dims[self.dims.len() - 1];
            let dv = unsafe { dout.host() };
            let d: Vec<f32> = (0..batch).flat_map(|b| dv[b * ld_dout..b * ld_dout + n].to_vec()).collect();
            let (g, dxv) = self.backward_cpu(unsafe { p32.host() }, unsafe { &x.host()[..batch * self.dims[0]] }, batch, nm, &d, true);
            let gd = unsafe { grad.host_mut() };
            for (a, b) in gd.iter_mut().zip(g) {
                *a += b;
            }
            if let Some(dx) = dx {
                unsafe { dx.host_mut()[..dxv.len()].copy_from_slice(&dxv) };
            }
            let _ = save;
            return Ok(());
        }
        crate::guard::note(crate::guard::Kind::Launch);
        #[cfg(fta_cuda)]
        {
            let ni = norm.map(|(_, i)| i.ptr as *const f32).unwrap_or(std::ptr::null());
            let dxp = dx.map(|d| d.ptr as *mut f32).unwrap_or(std::ptr::null_mut());
            ck(unsafe { fta_mlp_backward(&self.desc, wq.ptr as *const u16, save.ptr as *const u16, dout.ptr as *const f32, ld_dout as i32, batch as i32, ws.ptr as *mut f32, grad.ptr as *mut f32, dxp, ni, s.raw()) }, "fused_mlp backward")?;
        }
        let _ = (s, wq, p32, x);
        Ok(())
    }

    fn act_f(&self, z: f32) -> f32 {
        match self.act {
            Act::Tanh => z.tanh(),
            Act::Relu => z.max(0.0),
            Act::Identity => z,
        }
    }
    fn dact(&self, h: f32) -> f32 {
        match self.act {
            Act::Tanh => 1.0 - h * h,
            Act::Relu => (h > 0.0) as i32 as f32,
            Act::Identity => 1.0,
        }
    }

    /// CPU reference forward. `round = true` mirrors the device numerics (bf16 operands and
    /// activations, fp32 accumulate, fp32 head); `false` is plain fp32 (finite differences).
    pub fn forward_cpu(&self, p: &[f32], x: &[f32], batch: usize, norm: Option<(&[f32], &[f32])>, round: bool) -> Vec<f32> {
        self.forward_cpu_full(p, x, batch, norm, round).0
    }
    #[allow(clippy::type_complexity)]
    fn forward_cpu_full(&self, p: &[f32], x: &[f32], batch: usize, norm: Option<(&[f32], &[f32])>, round: bool) -> (Vec<f32>, Vec<Vec<f32>>) {
        let r = |v: f32| if round { rbf(v) } else { v };
        let nl = self.dims.len() - 1;
        let pd: Vec<usize> = self.desc.pdim[..=nl].iter().map(|&v| v as usize).collect();
        let mut saved = vec![];
        let mut h = vec![0f32; batch * pd[0]];
        for b in 0..batch {
            for c in 0..self.dims[0] {
                let mut v = x[b * self.dims[0] + c];
                if let Some((m, i)) = norm {
                    v = (v - m[c]) * i[c];
                }
                h[b * pd[0] + c] = r(v);
            }
        }
        for l in 0..nl {
            saved.push(h.clone());
            let (k, n) = (pd[l], pd[l + 1]);
            let mut o = vec![0f32; batch * n];
            for b in 0..batch {
                for j in 0..n {
                    let mut acc = 0f32;
                    for c in 0..k {
                        acc += r(p[self.desc.woff[l] as usize + j * k + c]) * h[b * k + c];
                    }
                    let z = acc + p[self.desc.boff[l] as usize + j];
                    o[b * n + j] = if l == nl - 1 { z } else { r(self.act_f(z)) };
                }
            }
            h = o;
        }
        let n = self.dims[nl];
        let out = (0..batch).flat_map(|b| h[b * pd[nl]..b * pd[nl] + n].to_vec()).collect();
        (out, saved)
    }

    /// CPU reference backward: (grad [param_len], dx [batch][in]).
    pub fn backward_cpu(&self, p: &[f32], x: &[f32], batch: usize, norm: Option<(&[f32], &[f32])>, dout: &[f32], round: bool) -> (Vec<f32>, Vec<f32>) {
        let r = |v: f32| if round { rbf(v) } else { v };
        let nl = self.dims.len() - 1;
        let pd: Vec<usize> = self.desc.pdim[..=nl].iter().map(|&v| v as usize).collect();
        let (_, saved) = self.forward_cpu_full(p, x, batch, norm, round);
        let mut g = vec![0f32; self.param_len()];
        let nout = self.dims[nl];
        let mut dz = vec![0f32; batch * pd[nl]];
        for b in 0..batch {
            dz[b * pd[nl]..b * pd[nl] + nout].copy_from_slice(&dout[b * nout..(b + 1) * nout]);
        }
        let mut dx = vec![0f32; batch * self.dims[0]];
        for l in (0..nl).rev() {
            let (k, n) = (pd[l], pd[l + 1]);
            let hl = &saved[l];
            for j in 0..n {
                g[self.desc.boff[l] as usize + j] = (0..batch).map(|b| dz[b * n + j]).sum();
                for c in 0..k {
                    g[self.desc.woff[l] as usize + j * k + c] = (0..batch).map(|b| r(dz[b * n + j]) * hl[b * k + c]).sum();
                }
            }
            let mut dh = vec![0f32; batch * k];
            for b in 0..batch {
                for c in 0..k {
                    dh[b * k + c] = (0..n).map(|j| r(dz[b * n + j]) * r(p[self.desc.woff[l] as usize + j * k + c])).sum();
                }
            }
            if l == 0 {
                for b in 0..batch {
                    for c in 0..self.dims[0] {
                        dx[b * self.dims[0] + c] = dh[b * k + c] * norm.map(|(_, i)| i[c]).unwrap_or(1.0);
                    }
                }
            } else {
                for (i, v) in dh.iter_mut().enumerate() {
                    *v *= self.dact(hl[i]);
                }
            }
            dz = dh;
        }
        (g, dx)
    }
}
