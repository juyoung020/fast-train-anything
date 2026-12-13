use crate::stream::{Ctx, Stream};
use crate::types::*;

pub const STATS: usize = 6;
pub const ROWS_PER_BLOCK: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PpoCfg {
    pub b: i32,
    pub a: i32,
        pub ld: i32,
    pub clip: f32,
        pub vclip: f32,
    pub vf_coef: f32,
    pub ent_coef: f32,
    pub symmetric_clip: i32,
    pub norm_adv: i32,
}

#[cfg(fta_cuda)]
extern "C" {
    fn fta_ppo_loss(c: *const PpoCfg, out: *const f32, act: *const i32, old_logp: *const f32, adv: *const f32, ret: *const f32, old_v: *const f32, adv_stats: *const f32, dout: *mut f32, partials: *mut f32, stats: *mut f32, ctl: *mut std::ffi::c_void, s: *mut std::ffi::c_void) -> i32;
    fn fta_gae(r: *const f32, v: *const f32, last_v: *const f32, term: *const u8, trunc: *const u8, trunc_value: *const f32, next_done: *const u8, adv: *mut f32, ret: *mut f32, t: i32, b: i32, gamma: f32, lam: f32, mode: i32, s: *mut std::ffi::c_void) -> i32;
}

pub fn ppo_ws_len(b: usize) -> usize {
    b.div_ceil(ROWS_PER_BLOCK).max(1) * STATS
}

pub struct PpoIn {
        pub out: Dev<f32>,
    pub act: Dev<i32>,
    pub old_logp: Dev<f32>,
    pub adv: Dev<f32>,
    pub ret: Dev<f32>,
        pub old_v: Dev<f32>,
        pub adv_stats: Dev<f32>,
}

#[allow(clippy::too_many_arguments)]
pub fn ppo_loss(ctx: &Ctx, s: &Stream, c: &PpoCfg, i: &PpoIn, dout: Dev<f32>, ws: Dev<f32>, stats: Dev<f32>, ctl: Option<Dev<StepCtl>>) -> Res<()> {
    assert!(ws.len >= ppo_ws_len(c.b as usize) && stats.len >= STATS);
    if ctx.is_cpu() {
        unsafe {
            let (st, d) = ppo_loss_cpu(c, i.out.host(), i.act.host(), i.old_logp.host(), i.adv.host(), i.ret.host(), if i.old_v.is_null() { None } else { Some(i.old_v.host()) }, if i.adv_stats.is_null() { None } else { Some(i.adv_stats.host()) });
            let dd = dout.host_mut();
            for r in 0..c.b as usize {
                for k in 0..=c.a as usize {
                    dd[r * c.ld as usize + k] = d[r * c.ld as usize + k];
                }
            }
            stats.host_mut()[..STATS].copy_from_slice(&st);
            if let (false, Some(cl)) = (st[0].is_finite(), ctl) {
                cl.host_mut()[0].nonfinite = 1;
            }
        }
        return Ok(());
    }
    crate::guard::note(crate::guard::Kind::Launch);
    #[cfg(fta_cuda)]
    ck(
        unsafe {
            fta_ppo_loss(c, i.out.ptr as *const f32, i.act.ptr as *const i32, i.old_logp.ptr as *const f32, i.adv.ptr as *const f32, i.ret.ptr as *const f32, i.old_v.ptr as *const f32, i.adv_stats.ptr as *const f32, dout.ptr as *mut f32, ws.ptr as *mut f32, stats.ptr as *mut f32, ctl.map(|c| c.raw()).unwrap_or(std::ptr::null_mut()), s.raw())
        },
        "ppo_loss",
    )?;
    let _ = (s, ctl);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn ppo_loss_cpu(c: &PpoCfg, out: &[f32], act: &[i32], old_logp: &[f32], adv: &[f32], ret: &[f32], old_v: Option<&[f32]>, adv_stats: Option<&[f32]>) -> ([f32; STATS], Vec<f32>) {
    let (b, a, ld) = (c.b as usize, c.a as usize, c.ld as usize);
    let mut st = [0f64; STATS];
    let mut d = vec![0f32; b * ld];
    let inv_b = 1.0 / b as f64;
    for r in 0..b {
        let z: Vec<f64> = (0..a).map(|k| out[r * ld + k] as f64).collect();
        let mx = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let se: f64 = z.iter().map(|v| (v - mx).exp()).sum();
        let lse = mx + se.ln();
        let p: Vec<f64> = z.iter().map(|v| (v - lse).exp()).collect();
        let ent: f64 = -(0..a).map(|k| p[k] * (z[k] - lse)).sum::<f64>();
        let at = act[r] as usize;
        let logp = z[at] - lse;
        let mut ad = adv[r] as f64;
        if c.norm_adv != 0 {
            let s = adv_stats.unwrap();
            let var = s[2] as f64 / (s[0] as f64 - 1.0).max(1.0);
            ad = (ad - s[1] as f64) / (var.sqrt() + 1e-8);
        }
        let logr = logp - old_logp[r] as f64;
        let ratio = logr.exp();
        let eps = c.clip as f64;
        let lo = if c.symmetric_clip != 0 { 1.0 / (1.0 + eps) } else { 1.0 - eps };
        let rc = ratio.clamp(lo, 1.0 + eps);
        let (l1, l2) = (-ad * ratio, -ad * rc);
        let pg = l1.max(l2);
        let dlogp = if l1 >= l2 { -ad * ratio } else { 0.0 };
        let v = out[r * ld + a] as f64;
        let rr = ret[r] as f64;
        let (vl, dv) = if c.vclip > 0.0 {
            let ov = old_v.unwrap()[r] as f64;
            let e = c.vclip as f64;
            let vc = ov + (v - ov).clamp(-e, e);
            let (u1, u2) = ((v - rr).powi(2), (vc - rr).powi(2));
            (0.5 * u1.max(u2), if u1 >= u2 { v - rr } else if (v - ov).abs() < e { vc - rr } else { 0.0 })
        } else {
            (0.5 * (v - rr).powi(2), v - rr)
        };
        for k in 0..a {
            let lp = z[k] - lse;
            d[r * ld + k] = (inv_b * (dlogp * ((k == at) as i32 as f64 - p[k]) + c.ent_coef as f64 * p[k] * (lp + ent))) as f32;
        }
        d[r * ld + a] = (inv_b * c.vf_coef as f64 * dv) as f32;
        let loss = pg - c.ent_coef as f64 * ent + c.vf_coef as f64 * vl;
        for (k, x) in [loss, pg, vl, ent, (ratio - 1.0) - logr, ((ratio - 1.0).abs() > eps) as i32 as f64].into_iter().enumerate() {
            st[k] += x;
        }
    }
    (st.map(|x| (x * inv_b) as f32), d)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Autoreset {
        SameStep = 0,
        NextStep = 1,
}

pub struct GaeIn {
        pub rewards: Dev<f32>,
    pub values: Dev<f32>,
        pub last_value: Dev<f32>,
        pub term: Dev<u8>,
        pub trunc: Dev<u8>,
        pub trunc_value: Dev<f32>,
        pub next_done: Dev<u8>,
}

#[allow(clippy::too_many_arguments)]
pub fn gae(ctx: &Ctx, s: &Stream, i: &GaeIn, adv: Dev<f32>, ret: Dev<f32>, t: usize, b: usize, gamma: f32, lam: f32, mode: Autoreset) -> Res<()> {
    if ctx.is_cpu() {
        unsafe {
            let o = |d: Dev<u8>| if d.is_null() { None } else { Some(d.host()) };
            let of = |d: Dev<f32>| if d.is_null() { None } else { Some(d.host()) };
            gae_cpu(i.rewards.host(), i.values.host(), i.last_value.host(), i.term.host(), o(i.trunc), of(i.trunc_value), o(i.next_done), adv.host_mut(), ret.host_mut(), t, b, gamma, lam, mode);
        }
        return Ok(());
    }
    crate::guard::note(crate::guard::Kind::Launch);
    #[cfg(fta_cuda)]
    ck(
        unsafe { fta_gae(i.rewards.ptr as *const f32, i.values.ptr as *const f32, i.last_value.ptr as *const f32, i.term.ptr as *const u8, i.trunc.ptr as *const u8, i.trunc_value.ptr as *const f32, i.next_done.ptr as *const u8, adv.ptr as *mut f32, ret.ptr as *mut f32, t as i32, b as i32, gamma, lam, mode as i32, s.raw()) },
        "gae",
    )?;
    let _ = s;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn gae_cpu(r: &[f32], v: &[f32], last_v: &[f32], term: &[u8], trunc: Option<&[u8]>, trunc_value: Option<&[f32]>, next_done: Option<&[u8]>, adv: &mut [f32], ret: &mut [f32], t: usize, b: usize, gamma: f32, lam: f32, mode: Autoreset) {
    for e in 0..b {
        let mut a = 0f32;
        let mut nv = last_v[e];
        for tt in (0..t).rev() {
            let i = tt * b + e;
            let vt = v[i];
            let (delta, cont);
            if mode == Autoreset::NextStep {
                let nonterm = 1.0 - (if tt == t - 1 { next_done.unwrap()[e] } else { term[i + b] }) as f32;
                delta = (r[i] + (gamma * nv) * nonterm) - vt;
                cont = nonterm;
            } else {
                let te = term[i] != 0;
                let tr = trunc.map(|x| x[i] != 0).unwrap_or(false);
                let boot = if tr && trunc_value.is_some() { trunc_value.unwrap()[i] } else { nv };
                let mut nt = if te { 0.0 } else { 1.0 };
                if tr && trunc_value.is_none() {
                    nt = 0.0;
                }
                delta = (r[i] + (gamma * boot) * nt) - vt;
                cont = if te || tr { 0.0 } else { 1.0 };
            }
            a = delta + ((gamma * lam) * cont) * a;
            adv[i] = a;
            ret[i] = a + vt;
            nv = vt;
        }
    }
}
