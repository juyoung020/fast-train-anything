//! philox part: counter-based Philox4x32-10 (device side `kernels/philox.cuh`) and
//! [`InjectedRng`], which serves recorded random numbers behind the same call surface for
//! verification. Counter convention: `ctr = {env, draw_block, step, site}`, `key = seed`; a value
//! depends only on (seed, site, step, env, draw index), never on grid size or n_env. (A2)
use crate::stream::{Ctx, Stream};
use crate::types::*;

#[cfg(fta_cuda)]
extern "C" {
    fn fta_philox(out: *mut f32, n_env: i32, k: i32, seed: u64, site: u32, step_ptr: *const u64, step_add: u64, dist: i32, s: *mut std::ffi::c_void) -> i32;
    fn fta_copy_indexed(dst: *mut std::ffi::c_void, table: *const std::ffi::c_void, nbytes: usize, nrec: u64, step_ptr: *const u64, step_mul: u64, step_add: u64, s: *mut std::ffi::c_void) -> i32;
}

const M0: u32 = 0xD2511F53;
const M1: u32 = 0xCD9E8D57;
const W0: u32 = 0x9E3779B9;
const W1: u32 = 0xBB67AE85;

/// Philox4x32-10, host version (bit-identical to the device).
pub fn philox4x32(mut c: [u32; 4], mut k: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let p0 = M0 as u64 * c[0] as u64;
        let p1 = M1 as u64 * c[2] as u64;
        let (hi0, lo0, hi1, lo1) = ((p0 >> 32) as u32, p0 as u32, (p1 >> 32) as u32, p1 as u32);
        c = [hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0];
        k[0] = k[0].wrapping_add(W0);
        k[1] = k[1].wrapping_add(W1);
    }
    c
}
pub fn u01(x: u32) -> f32 {
    (x >> 8) as f32 * 5.960_464_5e-8
}
fn u01_open0(x: u32) -> f32 {
    ((x >> 8) + 1) as f32 * 5.960_464_5e-8
}

/// Stable 32-bit id of an RNG site name (`reset_done.uniform`, `#2` suffixes included).
pub fn site_id(name: &str) -> u32 {
    let mut h: u32 = 0x811c9dc5;
    for b in name.bytes() {
        h = (h ^ b as u32).wrapping_mul(0x01000193);
    }
    h
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dist {
    Uniform = 0,
    Normal = 1,
}

/// Where the step number comes from: a host constant, or the runner's device step counter plus an
/// offset (graph replays then draw fresh, reproducible numbers each step).
#[derive(Clone, Copy, Debug)]
pub enum StepSrc {
    Host(u64),
    Device(Dev<StepCtl>, u64),
}

/// `out[env*k + i]` for env < n_env, i < k.
pub fn philox_fill(ctx: &Ctx, s: &Stream, out: Dev<f32>, n_env: usize, k: usize, seed: u64, site: u32, step: StepSrc, dist: Dist) -> Res<()> {
    assert!(out.len >= n_env * k);
    if ctx.is_cpu() {
        let st = match step {
            StepSrc::Host(v) => v,
            StepSrc::Device(c, add) => (unsafe { c.host()[0].step }) + add,
        };
        philox_fill_cpu(unsafe { out.host_mut() }, n_env, k, seed, site, st, dist);
        return Ok(());
    }
    crate::guard::note(crate::guard::Kind::Launch);
    #[cfg(fta_cuda)]
    {
        let (p, add) = match step {
            StepSrc::Host(v) => (std::ptr::null(), v),
            StepSrc::Device(c, add) => (c.ptr as *const u64, add),
        };
        ck(unsafe { fta_philox(out.ptr as *mut f32, n_env as i32, k as i32, seed, site, p, add, dist as i32, s.raw()) }, "philox_fill")?;
    }
    let _ = s;
    Ok(())
}

pub fn philox_fill_cpu(out: &mut [f32], n_env: usize, k: usize, seed: u64, site: u32, step: u64, dist: Dist) {
    let key = [seed as u32, (seed >> 32) as u32];
    for env in 0..n_env {
        for b in 0..k.div_ceil(4) {
            let r = philox4x32([env as u32, b as u32, step as u32, site], key);
            let v = match dist {
                Dist::Uniform => [u01(r[0]), u01(r[1]), u01(r[2]), u01(r[3])],
                Dist::Normal => {
                    let r0 = (-2.0 * u01_open0(r[0]).ln()).sqrt();
                    let r1 = (-2.0 * u01_open0(r[2]).ln()).sqrt();
                    let (t0, t1) = (std::f32::consts::TAU * u01(r[1]), std::f32::consts::TAU * u01(r[3]));
                    [r0 * t0.cos(), r0 * t0.sin(), r1 * t1.cos(), r1 * t1.sin()]
                }
            };
            for q in 0..4 {
                if b * 4 + q < k {
                    out[env * k + b * 4 + q] = v[q];
                }
            }
        }
    }
}

/// Copy record `min(step, nrec-1)` of a device table `[nrec][dst.len]` into `dst`, where step comes
/// from the device counter (capturable; shared by injected RNG and module replay).
pub fn copy_indexed<T: Pod>(ctx: &Ctx, s: &Stream, dst: Dev<T>, table: Dev<T>, nrec: usize, step: StepSrc) -> Res<()> {
    copy_indexed_strided(ctx, s, dst, table, nrec, step, 1)
}
/// Like [`copy_indexed`] with record = step * `mul` + add (a kernel launched `mul` times per
/// step, launch `add`, serves its own record each call).
pub fn copy_indexed_strided<T: Pod>(ctx: &Ctx, s: &Stream, dst: Dev<T>, table: Dev<T>, nrec: usize, step: StepSrc, mul: u64) -> Res<()> {
    assert!(table.len >= nrec * dst.len && nrec > 0);
    assert_eq!(dst.bytes() % 4, 0, "copy_indexed: record size must be a multiple of 4 bytes");
    if ctx.is_cpu() {
        let st = match step {
            StepSrc::Host(v) => v,
            StepSrc::Device(c, add) => (unsafe { c.host()[0].step }) * mul + add,
        } as usize;
        let r = st.min(nrec - 1);
        unsafe { dst.host_mut().copy_from_slice(&table.host()[r * dst.len..(r + 1) * dst.len]) };
        return Ok(());
    }
    crate::guard::note(crate::guard::Kind::Launch);
    #[cfg(fta_cuda)]
    {
        let (p, add) = match step {
            StepSrc::Host(v) => (std::ptr::null(), v),
            StepSrc::Device(c, add) => (c.ptr as *const u64, add),
        };
        ck(unsafe { fta_copy_indexed(dst.raw(), table.raw(), dst.bytes(), nrec as u64, p, mul, add, s.raw()) }, "copy_indexed")?;
    }
    let _ = s;
    Ok(())
}

/// One RNG call surface for slot code: `Philox` generates, `Injected` serves recorded draws.
pub enum Rng {
    Philox { seed: u64 },
    Injected(InjectedRng),
}

/// Recorded draws per site: a device table `[calls][n]` (uploaded once at setup from
/// `rng/seed<s>.safetensors`, tensors `<site>@<call>`), served by the device step counter.
pub struct InjectedRng {
    pub sites: Vec<(u32, String, Dev<f32>, usize)>, // (site id, name, table, calls)
}

impl Rng {
    /// Fill `out[n_env*k]` for `site` at `step`.
    pub fn fill(&self, ctx: &Ctx, s: &Stream, out: Dev<f32>, n_env: usize, k: usize, site: u32, step: StepSrc, dist: Dist) -> Res<()> {
        match self {
            Rng::Philox { seed } => philox_fill(ctx, s, out, n_env, k, *seed, site, step, dist),
            Rng::Injected(inj) => {
                let Some((_, name, table, calls)) = inj.sites.iter().find(|x| x.0 == site) else {
                    crate::fta_bail!("injected rng: no recorded draws for site {site:#x} (the reference never drew here: check the site name in spec.yaml rng_sites)");
                };
                if table.len < calls * n_env * k {
                    crate::fta_bail!("injected rng: site {name} records {} values per call, slot asks {}", table.len / calls.max(&1), n_env * k);
                }
                copy_indexed(ctx, s, out.slice(0, n_env * k), *table, *calls, step)
            }
        }
    }
}
