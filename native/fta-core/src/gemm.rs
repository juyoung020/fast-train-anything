//! gemm_lt part: cuBLASLt matmul for layers too large for `fused_mlp`, with fused epilogues
//! (bias, relu/gelu), `beta` accumulation into C (e.g. `grad += ...` straight into the fp32 flat
//! grad), bf16 inputs with fp32 accumulation (TF32 opt-in for fp32 inputs). The algorithm is
//! chosen once when the plan is made (heuristic, or timing the top-k candidates), optionally
//! cached in a file keyed by shape, types, epilogue, device and cuBLASLt version and validated
//! with `cublasLtMatmulAlgoCheck` on reuse; never inside the step. Row-major semantics:
//! `D[M][N] = epi(alpha * A[M][K] op(B) + bias[N]) + beta * C`. (A3)
use crate::stream::{Ctx, Stream};
use crate::types::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Epilogue {
    Default = 1,
    Relu = 2,
    Bias = 4,
    ReluBias = 6,
    Gelu = 32,
    GeluBias = 36,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    F32 = 0,
    Bf16 = 1,
}

#[cfg(fta_cuda)]
extern "C" {
    fn fta_lt_create(h: *mut *mut std::ffi::c_void) -> i32;
    fn fta_lt_destroy(h: *mut std::ffi::c_void) -> i32;
    fn fta_lt_version() -> usize;
    fn fta_lt_plan(h: *mut std::ffi::c_void, out: *mut *mut std::ffi::c_void, m: i32, n: i32, k: i32, trans_b: i32, ta: i32, tb: i32, tc: i32, td: i32, epi: i32, compute: i32, ws_limit: usize, algo_in: *const u8, algo_out: *mut u8, time_topk: i32, a: *const std::ffi::c_void, b: *const std::ffi::c_void, c: *mut std::ffi::c_void, d: *mut std::ffi::c_void, bias: *const std::ffi::c_void, ws: *mut std::ffi::c_void, s: *mut std::ffi::c_void) -> i32;
    fn fta_lt_ws_need(plan: *mut std::ffi::c_void) -> usize;
    fn fta_lt_run(h: *mut std::ffi::c_void, plan: *mut std::ffi::c_void, alpha: f32, a: *const std::ffi::c_void, b: *const std::ffi::c_void, beta: f32, c: *const std::ffi::c_void, d: *mut std::ffi::c_void, bias: *const std::ffi::c_void, ws: *mut std::ffi::c_void, ws_size: usize, s: *mut std::ffi::c_void) -> i32;
    fn fta_lt_plan_destroy(plan: *mut std::ffi::c_void);
}

#[cfg(fta_cuda)]
fn lt_ck(code: i32, what: &str) -> Res<()> {
    match code {
        0 => Ok(()),
        c if c >= 1000 => Err(Error(format!("{what}: cuBLASLt status {} (stage {})", c % 1000, c / 1000))),
        c => ck(c, what),
    }
}

/// cuBLASLt handle, created once at setup (outside the measured region).
pub struct LtHandle {
    raw: *mut std::ffi::c_void,
}
unsafe impl Send for LtHandle {}
unsafe impl Sync for LtHandle {}
impl LtHandle {
    pub fn new(ctx: &Ctx) -> Res<LtHandle> {
        #[cfg(fta_cuda)]
        if ctx.is_cuda() {
            let mut h = std::ptr::null_mut();
            ck(unsafe { fta_lt_create(&mut h) }, "cublasLtCreate")?;
            return Ok(LtHandle { raw: h });
        }
        let _ = ctx;
        Ok(LtHandle { raw: std::ptr::null_mut() })
    }
    pub fn version() -> usize {
        #[cfg(fta_cuda)]
        return unsafe { fta_lt_version() };
        #[allow(unreachable_code)]
        0
    }
}
impl Drop for LtHandle {
    fn drop(&mut self) {
        #[cfg(fta_cuda)]
        if !self.raw.is_null() {
            unsafe { fta_lt_destroy(self.raw) };
        }
    }
}

#[derive(Clone, Debug)]
pub struct GemmSpec {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    /// B stored [N][K] (use its transpose)
    pub trans_b: bool,
    pub ta: Ty,
    pub tb: Ty,
    pub tc: Ty,
    pub td: Ty,
    pub epi: Epilogue,
    /// TF32 compute for fp32 inputs
    pub tf32: bool,
    pub ws_limit: usize,
}
impl GemmSpec {
    /// bf16 A/B, output type `out`, fp32 accumulate.
    pub fn bf16(m: usize, n: usize, k: usize, trans_b: bool, out: Ty, epi: Epilogue) -> GemmSpec {
        GemmSpec { m, n, k, trans_b, ta: Ty::Bf16, tb: Ty::Bf16, tc: out, td: out, epi, tf32: false, ws_limit: 32 << 20 }
    }
    pub fn key(&self, ctx: &Ctx) -> String {
        format!(
            "{}x{}x{} tb{} {:?}{:?}{:?}{:?} {:?} tf32={} ws{} | {} sm_{}{} lt{}",
            self.m, self.n, self.k, self.trans_b as u8, self.ta, self.tb, self.tc, self.td, self.epi, self.tf32, self.ws_limit, ctx.info.name, ctx.info.cc.0, ctx.info.cc.1, LtHandle::version()
        )
    }
}

/// A planned matmul (algorithm fixed at plan time).
pub struct GemmLt {
    pub spec: GemmSpec,
    plan: *mut std::ffi::c_void,
    pub ws_need: usize,
    pub from_cache: bool,
}
unsafe impl Send for GemmLt {}
unsafe impl Sync for GemmLt {}

/// Buffers for timing the top-k heuristic candidates once at setup.
pub struct Probe<'a> {
    pub s: &'a Stream,
    pub a: u64,
    pub b: u64,
    pub c: u64,
    pub d: u64,
    pub ws: Dev<u8>,
    pub topk: usize,
}

impl GemmLt {
    /// Plan once: cache hit (validated) or heuristic / timed top-k. `cache` = file of
    /// `key<TAB>hex` lines, created or extended.
    pub fn plan(ctx: &Ctx, h: &LtHandle, spec: GemmSpec, probe: Option<Probe>, cache: Option<&std::path::Path>) -> Res<GemmLt> {
        if ctx.is_cpu() {
            return Ok(GemmLt { spec, plan: std::ptr::null_mut(), ws_need: 0, from_cache: false });
        }
        #[cfg(fta_cuda)]
        {
            let key = spec.key(ctx);
            let cached: Option<Vec<u8>> = cache
                .and_then(|p| std::fs::read_to_string(p).ok())
                .and_then(|t| t.lines().find_map(|l| l.split_once('\t').filter(|(k, _)| *k == key).map(|(_, v)| (0..v.len() / 2).filter_map(|i| u8::from_str_radix(&v[2 * i..2 * i + 2], 16).ok()).collect::<Vec<u8>>())))
                .filter(|v| v.len() == 64);
            let mut out = [0u8; 64];
            let mut plan = std::ptr::null_mut();
            let (a, b, c, d, ws, s, topk) = match &probe {
                Some(p) => (p.a, p.b, p.c, p.d, p.ws.ptr, p.s.raw(), p.topk as i32),
                None => (0, 0, 0, 0, 0, std::ptr::null_mut(), 0),
            };
            let ws_limit = probe.as_ref().map(|p| p.ws.len.min(spec.ws_limit)).unwrap_or(spec.ws_limit);
            lt_ck(
                unsafe {
                    fta_lt_plan(h.raw, &mut plan, spec.m as i32, spec.n as i32, spec.k as i32, spec.trans_b as i32, spec.ta as i32, spec.tb as i32, spec.tc as i32, spec.td as i32, spec.epi as i32, spec.tf32 as i32, ws_limit, cached.as_ref().map(|v| v.as_ptr()).unwrap_or(std::ptr::null()), out.as_mut_ptr(), topk, a as *const _, b as *const _, c as *mut _, d as *mut _, std::ptr::null(), ws as *mut _, s)
                },
                "cublasLt plan",
            )?;
            let from_cache = cached.as_deref() == Some(&out[..]);
            if let (Some(p), false) = (cache, from_cache) {
                let hex: String = out.iter().map(|b| format!("{b:02x}")).collect();
                let old = std::fs::read_to_string(p).unwrap_or_default();
                let mut t: String = old.lines().filter(|l| !l.starts_with(&format!("{key}\t"))).map(|l| format!("{l}\n")).collect();
                t.push_str(&format!("{key}\t{hex}\n"));
                let _ = std::fs::write(p, t);
            }
            let ws_need = unsafe { fta_lt_ws_need(plan) };
            Ok(GemmLt { spec, plan, ws_need, from_cache })
        }
        #[cfg(not(fta_cuda))]
        {
            let _ = (h, probe, cache);
            unreachable!()
        }
    }

    /// Enqueue `D = epi(alpha*A op(B) + bias) + beta*C` (capturable; C may equal D).
    #[allow(clippy::too_many_arguments)]
    pub fn run(&self, ctx: &Ctx, h: &LtHandle, s: &Stream, alpha: f32, a: u64, b: u64, beta: f32, c: u64, d: u64, bias: Option<Dev<f32>>, ws: Dev<u8>) -> Res<()> {
        if ctx.is_cpu() {
            crate::fta_bail!("gemm_lt::run on CPU: use gemm_cpu (CPU builds compute layers with the reference)");
        }
        if ws.len < self.ws_need {
            crate::fta_bail!("gemm_lt: workspace {} < {} needed", ws.len, self.ws_need);
        }
        crate::guard::note(crate::guard::Kind::Launch);
        #[cfg(fta_cuda)]
        lt_ck(unsafe { fta_lt_run(h.raw, self.plan, alpha, a as *const _, b as *const _, beta, c as *const _, d as *mut _, bias.map(|x| x.ptr as *const std::ffi::c_void).unwrap_or(std::ptr::null()), ws.raw(), ws.len, s.raw()) }, "cublasLtMatmul")?;
        let _ = (h, s, alpha, a, b, beta, c, d, bias);
        Ok(())
    }
}
impl Drop for GemmLt {
    fn drop(&mut self) {
        #[cfg(fta_cuda)]
        if !self.plan.is_null() {
            unsafe { fta_lt_plan_destroy(self.plan) };
        }
    }
}

/// CPU reference (row-major; `a`, `b` already rounded to their storage type by the caller).
#[allow(clippy::too_many_arguments)]
pub fn gemm_cpu(m: usize, n: usize, k: usize, trans_b: bool, alpha: f32, a: &[f32], b: &[f32], beta: f32, c: &[f32], bias: Option<&[f32]>, epi: Epilogue) -> Vec<f32> {
    let mut d = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0f64;
            for p in 0..k {
                let bv = if trans_b { b[j * k + p] } else { b[p * n + j] };
                acc += a[i * k + p] as f64 * bv as f64;
            }
            let mut z = alpha * acc as f32;
            if let Some(bb) = bias {
                z += bb[j];
            }
            z = match epi {
                Epilogue::Relu | Epilogue::ReluBias => z.max(0.0),
                Epilogue::Gelu | Epilogue::GeluBias => 0.5 * z * (1.0 + (0.797_884_6 * (z + 0.044715 * z * z * z)).tanh()),
                _ => z,
            };
            d[i * n + j] = z + if beta != 0.0 { beta * c[i * n + j] } else { 0.0 };
        }
    }
    d
}
