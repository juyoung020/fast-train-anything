//! tile part: 128-bit coalesced tile load/store with cache policies, any alignment, XOR-swizzled
//! smem staging (device side in `kernels/tile.cuh`). Rust launchers: [`copy`] (any-alignment bulk
//! copy, e.g. minibatch gather / checkpoint staging) and [`transpose`] (swizzled smem tile). (A2)
use crate::stream::{Ctx, Stream};
use crate::types::*;

/// Cache policy (`FtaCachePolicy` in tile.cuh).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    Default = 0,
    /// L2 only
    Cg = 1,
    /// streaming, evict first (read-once/write-once)
    Cs = 2,
    /// L1::no_allocate
    NoAllocate = 3,
    /// L2 evict_first cache policy
    EvictFirst = 4,
}

#[cfg(fta_cuda)]
extern "C" {
    fn fta_copy(dst: *mut std::ffi::c_void, src: *const std::ffi::c_void, n: usize, policy: i32, sms: i32, s: *mut std::ffi::c_void) -> i32;
    fn fta_transpose_f32(out: *mut f32, inp: *const f32, rows: i32, cols: i32, s: *mut std::ffi::c_void) -> i32;
}

/// Byte copy `src -> dst` for any alignment of either pointer (capturable).
pub fn copy<T: Pod>(ctx: &Ctx, s: &Stream, dst: Dev<T>, src: Dev<T>, policy: Policy) -> Res<()> {
    assert!(src.len <= dst.len);
    if ctx.is_cpu() {
        copy_cpu(unsafe { dst.host_mut() }, unsafe { src.host() });
        return Ok(());
    }
    crate::guard::note(crate::guard::Kind::Launch);
    #[cfg(fta_cuda)]
    ck(unsafe { fta_copy(dst.raw(), src.raw(), src.bytes(), policy as i32, ctx.info.sm_count, s.raw()) }, "tile::copy")?;
    let _ = (s, policy);
    Ok(())
}
pub fn copy_cpu<T: Pod>(dst: &mut [T], src: &[T]) {
    dst[..src.len()].copy_from_slice(src)
}

/// `out[c][r] = inp[r][c]` for a row-major `rows x cols` f32 matrix (capturable).
pub fn transpose(ctx: &Ctx, s: &Stream, out: Dev<f32>, inp: Dev<f32>, rows: usize, cols: usize) -> Res<()> {
    assert!(inp.len >= rows * cols && out.len >= rows * cols);
    if ctx.is_cpu() {
        transpose_cpu(unsafe { out.host_mut() }, unsafe { inp.host() }, rows, cols);
        return Ok(());
    }
    crate::guard::note(crate::guard::Kind::Launch);
    #[cfg(fta_cuda)]
    ck(unsafe { fta_transpose_f32(out.ptr as *mut f32, inp.ptr as *const f32, rows as i32, cols as i32, s.raw()) }, "tile::transpose")?;
    let _ = s;
    Ok(())
}
pub fn transpose_cpu(out: &mut [f32], inp: &[f32], rows: usize, cols: usize) {
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = inp[r * cols + c];
        }
    }
}

/// Byte offset of (row, byte) in an XOR-swizzled smem tile with `row_bytes`-byte rows (mirror of
/// `swz_offset` in tile.cuh, for host-side layout checks).
pub fn swz_offset(row_bytes: usize, row: usize, byte_in_row: usize) -> usize {
    let chunk = byte_in_row >> 4;
    row * row_bytes + (((chunk ^ (row & 7)) << 4) | (byte_in_row & 15))
}
