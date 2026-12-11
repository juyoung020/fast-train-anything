//! scan part: backward discounted linear recurrence `y[t] = x[t] + a[t] * y[t+1]`,
//! `y[T] = init[e]`, time-major `[T][B]` (device side `kernels/scan.cuh`). Two device paths:
//! sequential thread-per-env (bit-identical to [`scan_discounted_cpu`]) and a chunked parallel
//! scan with one block per env (log-depth affine composition; for few envs and long horizons).
//! GAE (`loss::gae`) is built on the same row recurrence. (A2)
use crate::stream::{Ctx, Stream};
use crate::types::*;

#[cfg(fta_cuda)]
extern "C" {
    fn fta_scan_discounted(x: *const f32, a: *const f32, init: *const f32, y: *mut f32, t: i32, b: i32, chunked: i32, s: *mut std::ffi::c_void) -> i32;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanPath {
    /// choose from the shape: chunked when the envs cannot fill the GPU and T is long
    Auto,
    Sequential,
    Chunked,
}

pub fn pick_path(ctx: &Ctx, t: usize, b: usize) -> ScanPath {
    let threads = ctx.info.sm_count.max(1) as usize * 512;
    if b * 4 < threads && t >= 256 {
        ScanPath::Chunked
    } else {
        ScanPath::Sequential
    }
}

pub fn scan_discounted(ctx: &Ctx, s: &Stream, x: Dev<f32>, a: Dev<f32>, init: Dev<f32>, y: Dev<f32>, t: usize, b: usize, path: ScanPath) -> Res<()> {
    assert!(x.len >= t * b && a.len >= t * b && y.len >= t * b);
    if ctx.is_cpu() {
        let init_v = if init.is_null() { None } else { Some(unsafe { init.host() }) };
        unsafe { scan_discounted_cpu(x.host(), a.host(), init_v, y.host_mut(), t, b) };
        return Ok(());
    }
    let path = if path == ScanPath::Auto { pick_path(ctx, t, b) } else { path };
    crate::guard::note(crate::guard::Kind::Launch);
    #[cfg(fta_cuda)]
    ck(unsafe { fta_scan_discounted(x.ptr as *const f32, a.ptr as *const f32, init.ptr as *const f32, y.ptr as *mut f32, t as i32, b as i32, (path == ScanPath::Chunked) as i32, s.raw()) }, "scan_discounted")?;
    let _ = (s, path);
    Ok(())
}

/// CPU reference (non-fused mul then add, like the device's `__fmul_rn`/`__fadd_rn`).
pub fn scan_discounted_cpu(x: &[f32], a: &[f32], init: Option<&[f32]>, y: &mut [f32], t: usize, b: usize) {
    for e in 0..b {
        let mut c = init.map(|v| v[e]).unwrap_or(0.0);
        for tt in (0..t).rev() {
            c = x[tt * b + e] + a[tt * b + e] * c;
            y[tt * b + e] = c;
        }
    }
}

/// compact part (vocab `compact`; nested here because `lib.rs` is frozen): stream compaction of a
/// flag array into the list of set indices. [`compact::compact`] is deterministic (count -> scan ->
/// write, stable order, bit-identical to [`compact::compact_cpu`]); [`compact::append`] is the
/// warp-aggregated atomic append (one atomic per warp; order not deterministic). Device helper
/// `warp_append` in `kernels/compact.cuh` for use inside slot kernels.
pub mod compact {
    use crate::stream::{Ctx, Stream};
    use crate::types::*;
    pub const CHUNK: usize = 2048;
    #[cfg(fta_cuda)]
    extern "C" {
        fn fta_compact(flags: *const u8, n: usize, out: *mut u32, count: *mut u32, ws: *mut u32, s: *mut std::ffi::c_void) -> i32;
        fn fta_append(flags: *const u8, n: usize, out: *mut u32, count: *mut u32, cap: u32, s: *mut std::ffi::c_void) -> i32;
    }
    pub fn workspace_len(n: usize) -> usize {
        n.div_ceil(CHUNK).max(1)
    }
    /// `out[..count] = indices i with flags[i] != 0`, ascending.
    pub fn compact(ctx: &Ctx, s: &Stream, flags: Dev<u8>, out: Dev<u32>, count: Dev<u32>, ws: Dev<u32>) -> Res<()> {
        assert!(out.len >= flags.len && ws.len >= workspace_len(flags.len));
        if ctx.is_cpu() {
            let v = compact_cpu(unsafe { flags.host() });
            unsafe {
                out.host_mut()[..v.len()].copy_from_slice(&v);
                count.host_mut()[0] = v.len() as u32;
            }
            return Ok(());
        }
        crate::guard::note(crate::guard::Kind::Launch);
        #[cfg(fta_cuda)]
        ck(unsafe { fta_compact(flags.ptr as *const u8, flags.len, out.ptr as *mut u32, count.ptr as *mut u32, ws.ptr as *mut u32, s.raw()) }, "compact")?;
        let _ = s;
        Ok(())
    }
    /// Unordered append of set indices, at most `out.len`; `count` gets the number of set flags
    /// (may exceed capacity: overflow is visible to the caller).
    pub fn append(ctx: &Ctx, s: &Stream, flags: Dev<u8>, out: Dev<u32>, count: Dev<u32>) -> Res<()> {
        if ctx.is_cpu() {
            let v = compact_cpu(unsafe { flags.host() });
            let o = unsafe { out.host_mut() };
            let k = v.len().min(o.len());
            o[..k].copy_from_slice(&v[..k]);
            unsafe { count.host_mut()[0] = v.len() as u32 };
            return Ok(());
        }
        crate::guard::note(crate::guard::Kind::Launch);
        #[cfg(fta_cuda)]
        ck(unsafe { fta_append(flags.ptr as *const u8, flags.len, out.ptr as *mut u32, count.ptr as *mut u32, out.len as u32, s.raw()) }, "append")?;
        let _ = s;
        Ok(())
    }
    pub fn compact_cpu(flags: &[u8]) -> Vec<u32> {
        flags.iter().enumerate().filter(|(_, &f)| f != 0).map(|(i, _)| i as u32).collect()
    }
}
