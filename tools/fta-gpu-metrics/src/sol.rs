//! Analytic speed-of-light: contract bytes/FLOPs ÷ measured time vs device peaks (no counters, no replay).

use fta_prof_model::Sol;

#[derive(Debug, Clone, PartialEq)]
pub struct DevicePeak {
    pub name: String,
    pub sms: u32,
    pub boost_mhz: u32,
    /// DRAM bandwidth, bytes/s
    pub dram_bw: f64,
    /// FP32 non-tensor FLOP/s (FMA = 2)
    pub fp32_flops: f64,
    /// Dense FP16 tensor FLOP/s (FP32 accumulate)
    pub tensor_fp16_flops: f64,
}

impl DevicePeak {
    /// Ridge point (FLOP/byte) of the FP32 roofline.
    pub fn ridge(&self) -> f64 { self.fp32_flops / self.dram_bw }
}

fn mk(name: &str, sms: u32, mhz: u32, bw_gbs: f64, fp32_tf: f64, tc_tf: f64) -> DevicePeak {
    DevicePeak { name: name.into(), sms, boost_mhz: mhz, dram_bw: bw_gbs * 1e9, fp32_flops: fp32_tf * 1e12, tensor_fp16_flops: tc_tf * 1e12 }
}

/// Spec-sheet peaks. FP32 = 2 * SMs * 128 lanes * boost clock.
/// `tensor_fp16_flops` = "Peak FP16 Tensor TFLOPS with FP32 Accumulate", dense (no sparsity).
/// Sources (checked 2026-12-12):
///  * RTX 50xx / 4090: NVIDIA RTX Blackwell GPU Architecture whitepaper
///    (images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf),
///    Appendix tables: 5090 209.5, 4090 165.2, 5080 112.6, 5070 Ti 87.9 (dense / sparse 419 / 330.4 / 225.1 / 175.8).
///    SMs, boost clock and memory bandwidth in the same tables.
///  * H100 SXM5 (FP16 Tensor 1,979 TFLOPS with sparsity -> 989.4 dense) and A100 (312 dense): NVIDIA datasheets.
pub fn peak_table() -> Vec<DevicePeak> {
    vec![
        // GB203, 70 SMs, 2452 MHz boost, 256-bit GDDR7 @ 28 Gbps.
        mk("NVIDIA GeForce RTX 5070 Ti", 70, 2452, 896.0, 2.0 * 70.0 * 128.0 * 2.452e-3, 87.9),
        mk("NVIDIA GeForce RTX 5080", 84, 2617, 960.0, 2.0 * 84.0 * 128.0 * 2.617e-3, 112.6),
        mk("NVIDIA GeForce RTX 5090", 170, 2407, 1792.0, 2.0 * 170.0 * 128.0 * 2.407e-3, 209.5),
        mk("NVIDIA GeForce RTX 4090", 128, 2520, 1008.0, 2.0 * 128.0 * 128.0 * 2.520e-3, 165.2),
        mk("NVIDIA H100 80GB HBM3", 132, 1980, 3350.0, 66.9, 989.4),
        mk("NVIDIA A100-SXM4-80GB", 108, 1410, 2039.0, 19.5, 312.0),
    ]
}

/// Lookup by (case-insensitive) substring of the CUDA device name.
pub fn peak_for(device_name: &str) -> Option<DevicePeak> {
    let d = device_name.to_ascii_lowercase();
    peak_table().into_iter().find(|p| { let n = p.name.to_ascii_lowercase(); d.contains(&n) || n.contains(&d) || d.contains(n.trim_start_matches("nvidia ").trim_start_matches("geforce ")) })
}

/// Classify: `memory` / `compute` when the dominant utilisation ≥ `LATENCY_PCT`; otherwise `latency`.
pub const LATENCY_PCT: f64 = 40.0;

pub fn sol(bytes: f64, flops: f64, dur_ns: u64, dev: &DevicePeak) -> Sol {
    let secs = (dur_ns.max(1)) as f64 * 1e-9;
    let bw = 100.0 * bytes / secs / dev.dram_bw;
    let fl = 100.0 * flops / secs / dev.fp32_flops;
    let bound = if bw.max(fl) < LATENCY_PCT { "latency" } else if bw >= fl { "memory" } else { "compute" };
    Sol { bytes, flops, achieved_bw_pct: bw, achieved_flops_pct: fl, bound: bound.into() }
}

/// Measured peaks via tiny PTX probes (copy bandwidth + FFMA throughput). Touches the GPU.
pub mod probe {
    use super::DevicePeak;
    use crate::ffi::{cu, cuda};
    use std::ffi::{c_void, CString};

    const PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64
.visible .entry fta_copy(.param .u64 src, .param .u64 dst, .param .u64 n4)
{
  .reg .pred p; .reg .b64 a<8>; .reg .f32 f<4>; .reg .b32 r<6>;
  ld.param.u64 a0, [src]; ld.param.u64 a1, [dst]; ld.param.u64 a2, [n4];
  mov.u32 r0, %ctaid.x; mov.u32 r1, %ntid.x; mov.u32 r2, %tid.x; mov.u32 r3, %nctaid.x;
  mad.wide.u32 a3, r0, r1, 0; cvt.u64.u32 a4, r2; add.u64 a3, a3, a4;
  mul.wide.u32 a5, r1, r3;
LOOP:
  setp.ge.u64 p, a3, a2; @p bra DONE;
  shl.b64 a6, a3, 4; add.u64 a7, a0, a6;
  ld.global.v4.f32 {f0,f1,f2,f3}, [a7];
  add.u64 a7, a1, a6;
  st.global.v4.f32 [a7], {f0,f1,f2,f3};
  add.u64 a3, a3, a5; bra LOOP;
DONE: ret;
}
.visible .entry fta_l1(.param .u64 src, .param .u64 out, .param .u32 iters)
{
  .reg .pred p; .reg .f32 f<16>; .reg .f32 s<4>; .reg .b32 r<6>; .reg .b64 a<4>;
  ld.param.u64 a0, [src]; ld.param.u32 r0, [iters]; mov.u32 r1, %tid.x;
  mov.f32 s0, 0f00000000; mov.f32 s1, 0f00000000; mov.f32 s2, 0f00000000; mov.f32 s3, 0f00000000;
LOOP:
  setp.eq.u32 p, r0, 0; @p bra DONE;
  and.b32 r2, r1, 255; mul.wide.u32 a1, r2, 16; add.u64 a2, a0, a1; ld.global.ca.v4.f32 {f0,f1,f2,f3}, [a2];
  add.u32 r3, r1, 64; and.b32 r3, r3, 255; mul.wide.u32 a1, r3, 16; add.u64 a2, a0, a1; ld.global.ca.v4.f32 {f4,f5,f6,f7}, [a2];
  add.u32 r3, r1, 128; and.b32 r3, r3, 255; mul.wide.u32 a1, r3, 16; add.u64 a2, a0, a1; ld.global.ca.v4.f32 {f8,f9,f10,f11}, [a2];
  add.u32 r3, r1, 192; and.b32 r3, r3, 255; mul.wide.u32 a1, r3, 16; add.u64 a2, a0, a1; ld.global.ca.v4.f32 {f12,f13,f14,f15}, [a2];
  add.f32 s0, s0, f0; add.f32 s0, s0, f1; add.f32 s0, s0, f2; add.f32 s0, s0, f3;
  add.f32 s1, s1, f4; add.f32 s1, s1, f5; add.f32 s1, s1, f6; add.f32 s1, s1, f7;
  add.f32 s2, s2, f8; add.f32 s2, s2, f9; add.f32 s2, s2, f10; add.f32 s2, s2, f11;
  add.f32 s3, s3, f12; add.f32 s3, s3, f13; add.f32 s3, s3, f14; add.f32 s3, s3, f15;
  mov.b32 r4, f0; add.u32 r1, r1, r4; // data is 0: same address, but ptxas cannot CSE loads across unrolled iterations
  add.u32 r1, r1, 32; sub.u32 r0, r0, 1; bra LOOP;
DONE:
  add.f32 s0, s0, s1; add.f32 s2, s2, s3; add.f32 s0, s0, s2;
  setp.ne.f32 p, s0, 0f7F800001; @p bra END;
  ld.param.u64 a3, [out]; st.global.f32 [a3], s0;
END: ret;
}
.visible .entry fta_fma(.param .u64 out, .param .u32 iters)
{
  .reg .pred p; .reg .f32 x<8>; .reg .b32 r<4>; .reg .b64 a<3>;
  ld.param.u32 r0, [iters];
  mov.u32 r1, %tid.x; cvt.rn.f32.u32 x0, r1;
  mov.f32 x1, x0; mov.f32 x2, x0; mov.f32 x3, x0; mov.f32 x4, x0; mov.f32 x5, x0; mov.f32 x6, x0; mov.f32 x7, x0;
LOOP:
  setp.eq.u32 p, r0, 0; @p bra DONE;
  fma.rn.f32 x0, x0, 0f3F7FFFFF, 0f3A83126F; fma.rn.f32 x1, x1, 0f3F7FFFFF, 0f3A83126F;
  fma.rn.f32 x2, x2, 0f3F7FFFFF, 0f3A83126F; fma.rn.f32 x3, x3, 0f3F7FFFFF, 0f3A83126F;
  fma.rn.f32 x4, x4, 0f3F7FFFFF, 0f3A83126F; fma.rn.f32 x5, x5, 0f3F7FFFFF, 0f3A83126F;
  fma.rn.f32 x6, x6, 0f3F7FFFFF, 0f3A83126F; fma.rn.f32 x7, x7, 0f3F7FFFFF, 0f3A83126F;
  sub.u32 r0, r0, 1; bra LOOP;
DONE:
  add.f32 x0, x0, x1; add.f32 x2, x2, x3; add.f32 x4, x4, x5; add.f32 x6, x6, x7;
  add.f32 x0, x0, x2; add.f32 x4, x4, x6; add.f32 x0, x0, x4;
  setp.ne.f32 p, x0, 0f7F800001; @p bra END;
  ld.param.u64 a0, [out]; st.global.f32 [a0], x0;
END: ret;
}
"#;

    pub struct Probe { pub module: *mut c_void, pub copy: *mut c_void, pub fma: *mut c_void, pub l1: *mut c_void, pub sms: u32 }

    pub fn load() -> Result<Probe, String> {
        let c = cuda()?;
        unsafe {
            cu((c.cuInit)(0), "cuInit")?;
            let mut dev = 0; cu((c.cuDeviceGet)(&mut dev, 0), "cuDeviceGet")?;
            let mut ctx = std::ptr::null_mut(); cu((c.cuDevicePrimaryCtxRetain)(&mut ctx, dev), "ctx")?;
            cu((c.cuCtxSetCurrent)(ctx), "setcur")?;
            let src = CString::new(PTX).unwrap();
            let mut m = std::ptr::null_mut(); cu((c.cuModuleLoadData)(&mut m, src.as_ptr() as *const c_void), "cuModuleLoadData(ptx)")?;
            let (mut f1, mut f2) = (std::ptr::null_mut(), std::ptr::null_mut());
            cu((c.cuModuleGetFunction)(&mut f1, m, c"fta_copy".as_ptr()), "fta_copy")?;
            cu((c.cuModuleGetFunction)(&mut f2, m, c"fta_fma".as_ptr()), "fta_fma")?;
            let mut f3 = std::ptr::null_mut();
            cu((c.cuModuleGetFunction)(&mut f3, m, c"fta_l1".as_ptr()), "fta_l1")?;
            let mut sms = 0; cu((c.cuDeviceGetAttribute)(&mut sms, 16 /*MULTIPROCESSOR_COUNT*/, dev), "attr")?;
            Ok(Probe { module: m, copy: f1, fma: f2, l1: f3, sms: sms as u32 })
        }
    }

    unsafe fn time(f: impl Fn() -> Result<(), String>) -> Result<f64, String> {
        let c = cuda()?;
        let (mut e0, mut e1) = (std::ptr::null_mut(), std::ptr::null_mut());
        cu((c.cuEventCreate)(&mut e0, 0), "ev")?; cu((c.cuEventCreate)(&mut e1, 0), "ev")?;
        f()?; // warm-up
        cu((c.cuEventRecord)(e0, std::ptr::null_mut()), "rec")?;
        f()?;
        cu((c.cuEventRecord)(e1, std::ptr::null_mut()), "rec")?;
        cu((c.cuEventSynchronize)(e1), "sync")?;
        let mut ms = 0f32; cu((c.cuEventElapsedTime)(&mut ms, e0, e1), "elapsed")?;
        Ok(ms as f64 * 1e-3)
    }

    /// Launch copy kernel over `bytes` (read+write). Returns seconds.
    pub fn run_copy(p: &Probe, src: u64, dst: u64, bytes: usize) -> Result<f64, String> {
        let c = cuda()?;
        unsafe {
            time(|| {
                let (mut s, mut d, mut n4) = (src, dst, (bytes / 16) as u64);
                let mut args = [&mut s as *mut _ as *mut c_void, &mut d as *mut _ as *mut c_void, &mut n4 as *mut _ as *mut c_void];
                cu((c.cuLaunchKernel)(p.copy, p.sms * 8, 1, 1, 256, 1, 1, 0, std::ptr::null_mut(), args.as_mut_ptr(), std::ptr::null_mut()), "launch copy")
            })
        }
    }

    pub fn run_fma(p: &Probe, out: u64, iters: u32) -> Result<(f64, f64), String> {
        let c = cuda()?;
        let (blocks, threads) = (p.sms * 16, 256u32);
        let s = unsafe {
            time(|| {
                let (mut o, mut it) = (out, iters);
                let mut args = [&mut o as *mut _ as *mut c_void, &mut it as *mut _ as *mut c_void];
                cu((c.cuLaunchKernel)(p.fma, blocks, 1, 1, threads, 1, 1, 0, std::ptr::null_mut(), args.as_mut_ptr(), std::ptr::null_mut()), "launch fma")
            })?
        };
        let flops = blocks as f64 * threads as f64 * iters as f64 * 8.0 * 2.0;
        Ok((s, flops))
    }

    /// L1 load bandwidth: every block re-reads the same 4 KiB with 128-bit `ld.global.ca`, so all loads
    /// after the first hit L1. Returns (seconds, bytes loaded). Measures the L1 roofline ceiling instead
    /// of the spec estimate (SMs x 128 B/clk x boost).
    pub fn run_l1(p: &Probe, src: u64, out: u64, iters: u32) -> Result<(f64, f64), String> {
        let c = cuda()?;
        let (blocks, threads) = (p.sms * 8, 256u32);
        let s = unsafe {
            time(|| {
                let (mut a, mut o, mut it) = (src, out, iters);
                let mut args = [&mut a as *mut _ as *mut c_void, &mut o as *mut _ as *mut c_void, &mut it as *mut _ as *mut c_void];
                cu((c.cuLaunchKernel)(p.l1, blocks, 1, 1, threads, 1, 1, 0, std::ptr::null_mut(), args.as_mut_ptr(), std::ptr::null_mut()), "launch l1")
            })?
        };
        Ok((s, blocks as f64 * threads as f64 * iters as f64 * 64.0))
    }

    /// Measure DRAM copy bandwidth and FP32 FMA throughput (~100 ms of GPU time).
    pub fn measure(name: &str) -> Result<DevicePeak, String> {
        let c = cuda()?;
        let p = load()?;
        let bytes = 512usize << 20;
        unsafe {
            let (mut a, mut b) = (0u64, 0u64);
            cu((c.cuMemAlloc)(&mut a, bytes), "alloc")?; cu((c.cuMemAlloc)(&mut b, bytes), "alloc")?;
            cu((c.cuMemsetD8)(a, 0, bytes), "memset")?;
            let s = run_copy(&p, a, b, bytes)?;
            let (fs, flops) = run_fma(&p, b, 4096)?;
            let _ = (c.cuMemFree)(a); let _ = (c.cuMemFree)(b);
            let mut d = super::peak_for(name).unwrap_or(DevicePeak { name: name.into(), sms: p.sms, boost_mhz: 0, dram_bw: 0.0, fp32_flops: 0.0, tensor_fp16_flops: 0.0 });
            d.dram_bw = 2.0 * bytes as f64 / s;
            d.fp32_flops = flops / fs;
            Ok(d)
        }
    }
}
