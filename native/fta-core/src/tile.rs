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

/// smallmat part (vocab `smallmat`; nested here because `lib.rs` is frozen). The part itself is the
/// header `kernels/smallmat.cuh` (fixed-size `SVec`/`SMat`/`SQuat`, Cholesky and branch-free
/// pivoted LU solves) used inside sim slot kernels. These launchers run it batched for parity tests
/// and for slots that just need "solve many small systems".
pub mod smallmat {
    use crate::stream::{Ctx, Stream};
    use crate::types::*;
    #[cfg(fta_cuda)]
    extern "C" {
        fn fta_small_solve(n: i32, a: *const f32, rhs: *const f32, x: *mut f32, batch: i32, method: i32, s: *mut std::ffi::c_void) -> i32;
        fn fta_qrotate(q: *const f32, v: *const f32, out: *mut f32, n: i32, s: *mut std::ffi::c_void) -> i32;
    }
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Method {
        Cholesky = 0,
        Lu = 1,
    }
    /// Batched `x[b] = A[b]^-1 rhs[b]` for n in {3, 6}; A row-major `[batch][n][n]`.
    pub fn solve(ctx: &Ctx, s: &Stream, n: usize, a: Dev<f32>, rhs: Dev<f32>, x: Dev<f32>, batch: usize, m: Method) -> Res<()> {
        if ctx.is_cpu() {
            let (av, rv, xv) = unsafe { (a.host(), rhs.host(), x.host_mut()) };
            for b in 0..batch {
                let r = solve_cpu(n, &av[b * n * n..(b + 1) * n * n], &rv[b * n..(b + 1) * n]);
                for i in 0..n {
                    xv[b * n + i] = r[i] as f32;
                }
            }
            return Ok(());
        }
        crate::guard::note(crate::guard::Kind::Launch);
        #[cfg(fta_cuda)]
        ck(unsafe { fta_small_solve(n as i32, a.ptr as *const f32, rhs.ptr as *const f32, x.ptr as *mut f32, batch as i32, m as i32, s.raw()) }, "smallmat::solve (n must be 3 or 6)")?;
        let _ = (s, m);
        Ok(())
    }
    /// out[i] = rotate(normalize(q[i]), v[i]); q as (w,x,y,z).
    pub fn qrotate(ctx: &Ctx, s: &Stream, q: Dev<f32>, v: Dev<f32>, out: Dev<f32>, n: usize) -> Res<()> {
        if ctx.is_cpu() {
            let (qv, vv, o) = unsafe { (q.host(), v.host(), out.host_mut()) };
            for i in 0..n {
                let r = qrotate_cpu([qv[4 * i], qv[4 * i + 1], qv[4 * i + 2], qv[4 * i + 3]], [vv[3 * i], vv[3 * i + 1], vv[3 * i + 2]]);
                o[3 * i..3 * i + 3].copy_from_slice(&r);
            }
            return Ok(());
        }
        crate::guard::note(crate::guard::Kind::Launch);
        #[cfg(fta_cuda)]
        ck(unsafe { fta_qrotate(q.ptr as *const f32, v.ptr as *const f32, out.ptr as *mut f32, n as i32, s.raw()) }, "smallmat::qrotate")?;
        let _ = s;
        Ok(())
    }
    /// f64 Gaussian elimination with partial pivoting (reference).
    pub fn solve_cpu(n: usize, a: &[f32], b: &[f32]) -> Vec<f64> {
        let mut m: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| a[i * n + j] as f64).collect()).collect();
        let mut r: Vec<f64> = b.iter().map(|&x| x as f64).collect();
        for j in 0..n {
            let p = (j..n).max_by(|&x, &y| m[x][j].abs().partial_cmp(&m[y][j].abs()).unwrap()).unwrap();
            m.swap(j, p);
            r.swap(j, p);
            for i in j + 1..n {
                let f = m[i][j] / m[j][j];
                for c in j..n {
                    m[i][c] -= f * m[j][c];
                }
                r[i] -= f * r[j];
            }
        }
        for i in (0..n).rev() {
            let mut s = r[i];
            for k in i + 1..n {
                s -= m[i][k] * r[k];
            }
            r[i] = s / m[i][i];
        }
        r
    }
    pub fn qrotate_cpu(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
        let n = (q.iter().map(|x| (*x as f64).powi(2)).sum::<f64>()).sqrt();
        let (w, x, y, z) = (q[0] as f64 / n, q[1] as f64 / n, q[2] as f64 / n, q[3] as f64 / n);
        let (vx, vy, vz) = (v[0] as f64, v[1] as f64, v[2] as f64);
        // R(q) v
        let r = [
            (1.0 - 2.0 * (y * y + z * z)) * vx + 2.0 * (x * y - w * z) * vy + 2.0 * (x * z + w * y) * vz,
            2.0 * (x * y + w * z) * vx + (1.0 - 2.0 * (x * x + z * z)) * vy + 2.0 * (y * z - w * x) * vz,
            2.0 * (x * z - w * y) * vx + 2.0 * (y * z + w * x) * vy + (1.0 - 2.0 * (x * x + y * y)) * vz,
        ];
        [r[0] as f32, r[1] as f32, r[2] as f32]
    }
}
