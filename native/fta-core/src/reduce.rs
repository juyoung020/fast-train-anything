//! reduce part: warp-shuffle/block reductions with a deterministic mode (device side
//! `kernels/reduce.cuh`). Deterministic mode: per-block partials over fixed 2048-element chunks,
//! then one block combines the partials in a fixed order. The tree is a function of `n` only, and
//! the device result is bit-identical to [`reduce_cpu`]. Fast mode: one atomic per block. (A2)
use crate::stream::{Ctx, Stream};
use crate::types::*;

pub const BLOCK: usize = 256;
pub const ITEMS: usize = 8;
pub const CHUNK: usize = BLOCK * ITEMS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Sum = 0,
    SumSq = 1,
    AbsMax = 2,
    Dot = 3,
}

#[cfg(fta_cuda)]
extern "C" {
    fn fta_reduce(op: i32, x: *const f32, y: *const f32, n: usize, out: *mut f32, partials: *mut f32, det: i32, s: *mut std::ffi::c_void) -> i32;
    fn fta_reduce_rows(op: i32, x: *const f32, y: *const f32, rows: usize, cols: usize, out: *mut f32, s: *mut std::ffi::c_void) -> i32;
    fn fta_moments(x: *const f32, n: usize, out3: *mut f32, partials: *mut f32, s: *mut std::ffi::c_void) -> i32;
}

/// Workspace floats needed by [`reduce`] / [`moments`] for `n` inputs (allocate once in the arena).
pub fn workspace_len(n: usize) -> usize {
    3 * n.div_ceil(CHUNK).max(1)
}

/// `out[0] = op(x[, y])` over n elements. `y` only for `Op::Dot` (else pass `Dev::null()`).
pub fn reduce(ctx: &Ctx, s: &Stream, op: Op, x: Dev<f32>, y: Dev<f32>, out: Dev<f32>, ws: Dev<f32>, det: bool) -> Res<()> {
    let n = x.len;
    if det {
        assert!(ws.len >= n.div_ceil(CHUNK).max(1), "reduce: workspace too small (use workspace_len)");
    }
    if ctx.is_cpu() {
        let yv = if y.is_null() { None } else { Some(unsafe { y.host() }) };
        unsafe { out.host_mut()[0] = reduce_cpu(op, x.host(), yv) };
        return Ok(());
    }
    crate::guard::note(crate::guard::Kind::Launch);
    #[cfg(fta_cuda)]
    ck(unsafe { fta_reduce(op as i32, x.ptr as *const f32, y.ptr as *const f32, n, out.ptr as *mut f32, ws.ptr as *mut f32, det as i32, s.raw()) }, "reduce")?;
    let _ = s;
    Ok(())
}

/// `out[r] = op(x[r, :])` for a row-major rows x cols matrix; one block per row, deterministic and
/// batch-invariant (a row's result does not depend on the number of rows).
pub fn reduce_rows(ctx: &Ctx, s: &Stream, op: Op, x: Dev<f32>, y: Dev<f32>, rows: usize, cols: usize, out: Dev<f32>) -> Res<()> {
    assert!(x.len >= rows * cols && out.len >= rows);
    if ctx.is_cpu() {
        let (xv, o) = unsafe { (x.host(), out.host_mut()) };
        for r in 0..rows {
            let yr = if y.is_null() { None } else { Some(unsafe { &y.host()[r * cols..(r + 1) * cols] }) };
            o[r] = reduce_cpu(op, &xv[r * cols..(r + 1) * cols], yr);
        }
        return Ok(());
    }
    crate::guard::note(crate::guard::Kind::Launch);
    #[cfg(fta_cuda)]
    ck(unsafe { fta_reduce_rows(op as i32, x.ptr as *const f32, y.ptr as *const f32, rows, cols, out.ptr as *mut f32, s.raw()) }, "reduce_rows")?;
    let _ = s;
    Ok(())
}

/// `out = [count, mean, M2]` (variance = M2/count) with Chan's parallel merge; deterministic.
pub fn moments(ctx: &Ctx, s: &Stream, x: Dev<f32>, out: Dev<f32>, ws: Dev<f32>) -> Res<()> {
    assert!(out.len >= 3 && ws.len >= workspace_len(x.len));
    if ctx.is_cpu() {
        let m = moments_cpu(unsafe { x.host() });
        unsafe { out.host_mut()[..3].copy_from_slice(&m) };
        return Ok(());
    }
    crate::guard::note(crate::guard::Kind::Launch);
    #[cfg(fta_cuda)]
    ck(unsafe { fta_moments(x.ptr as *const f32, x.len, out.ptr as *mut f32, ws.ptr as *mut f32, s.raw()) }, "moments")?;
    let _ = s;
    Ok(())
}

fn comb(op: Op, a: f32, b: f32) -> f32 {
    if op == Op::AbsMax {
        a.max(b)
    } else {
        a + b
    }
}
fn term(op: Op, x: f32, y: f32) -> f32 {
    match op {
        Op::SumSq => x * x,
        Op::AbsMax => x.abs(),
        Op::Dot => x * y,
        Op::Sum => x,
    }
}
fn butterfly(op: Op, v: &mut [f32; 32]) {
    let mut o = 16;
    while o > 0 {
        let c = *v;
        for l in 0..32 {
            v[l] = comb(op, c[l], c[l ^ o]);
        }
        o >>= 1;
    }
}
fn thread_chunk(op: Op, x: &[f32], y: Option<&[f32]>, base: usize, t: usize) -> f32 {
    let mut a = [0f32; 4];
    for k in 0..ITEMS {
        let i = base + t + k * BLOCK;
        let v = if i < x.len() { term(op, x[i], y.map(|y| y[i]).unwrap_or(0.0)) } else { 0.0 };
        a[k & 3] = comb(op, a[k & 3], v);
    }
    comb(op, comb(op, a[0], a[1]), comb(op, a[2], a[3]))
}
fn block_reduce_cpu(op: Op, vals: &[f32; BLOCK]) -> f32 {
    let mut slots = [0f32; 32];
    for w in 0..BLOCK / 32 {
        let mut v = [0f32; 32];
        v.copy_from_slice(&vals[w * 32..w * 32 + 32]);
        butterfly(op, &mut v);
        slots[w] = v[0];
    }
    butterfly(op, &mut slots);
    slots[0]
}
fn chunked(op_term: Op, op_comb: Op, x: &[f32], y: Option<&[f32]>) -> f32 {
    // one block walking the chunks of x in order (stage 2 / row reduce)
    let mut tot = 0f32;
    let mut base = 0;
    while base < x.len() {
        let mut v = [0f32; BLOCK];
        for (t, vt) in v.iter_mut().enumerate() {
            *vt = thread_chunk(op_term, x, y, base, t);
        }
        tot = comb(op_comb, tot, block_reduce_cpu(op_comb, &v));
        base += CHUNK;
    }
    tot
}
/// CPU reference, bit-identical to the deterministic device path (same tree, same rounding).
pub fn reduce_cpu(op: Op, x: &[f32], y: Option<&[f32]>) -> f32 {
    let n = x.len();
    let g = n.div_ceil(CHUNK).max(1);
    let mut partials = vec![0f32; g];
    for (b, p) in partials.iter_mut().enumerate() {
        let mut v = [0f32; BLOCK];
        for (t, vt) in v.iter_mut().enumerate() {
            *vt = thread_chunk(op, x, y, b * CHUNK, t);
        }
        *p = block_reduce_cpu(op, &v);
    }
    let op2 = if op == Op::AbsMax { Op::AbsMax } else { Op::Sum };
    chunked(op2, op2, &partials, None)
}
/// Row-reduce reference (same tree as the device's block-per-row kernel).
pub fn reduce_row_cpu(op: Op, x: &[f32], y: Option<&[f32]>) -> f32 {
    chunked(op, if op == Op::AbsMax { Op::AbsMax } else { Op::Sum }, x, y)
}
/// [count, mean, M2] in f64 (reference for the device's Chan merge; compare with tolerance).
pub fn moments_cpu(x: &[f32]) -> [f32; 3] {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n.max(1.0);
    let m2 = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>();
    [n as f32, mean as f32, m2 as f32]
}
