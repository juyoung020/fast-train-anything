//! fp32 CPU forward of one sequence (query path: no GPU, no lock). Mirrors the reference
//! `EmbeddingGemma2TextModel` + mean pooling + L2 normalize; weights stay bf16 and are widened on
//! the fly; matmuls are parallel over output features.
use crate::model::{bf, Weights};
use rayon::prelude::*;

/// y[t][n] = sum_k x[t][k] * w[n][k]
fn matmul(x: &[f32], t: usize, k: usize, w: &[u16], n: usize) -> Vec<f32> {
    let mut y = vec![0f32; t * n];
    // columns of y in parallel chunks: each worker reads its weight rows once for all tokens
    let chunk = 64;
    let cols: Vec<Vec<f32>> = (0..n.div_ceil(chunk))
        .into_par_iter()
        .map(|c| {
            let (n0, n1) = (c * chunk, ((c + 1) * chunk).min(n));
            let mut out = vec![0f32; t * (n1 - n0)];
            let mut wr = vec![0f32; k];
            for j in n0..n1 {
                for (d, s) in wr.iter_mut().zip(&w[j * k..(j + 1) * k]) {
                    *d = bf(*s);
                }
                for ti in 0..t {
                    let xr = &x[ti * k..(ti + 1) * k];
                    let mut acc = [0f32; 8];
                    let mut i = 0;
                    while i + 8 <= k {
                        for l in 0..8 {
                            acc[l] += xr[i + l] * wr[i + l];
                        }
                        i += 8;
                    }
                    let mut s: f32 = acc.iter().sum();
                    while i < k {
                        s += xr[i] * wr[i];
                        i += 1;
                    }
                    out[ti * (n1 - n0) + (j - n0)] = s;
                }
            }
            out
        })
        .collect();
    for (c, block) in cols.iter().enumerate() {
        let (n0, w_) = (c * chunk, block.len() / t.max(1));
        for ti in 0..t {
            y[ti * n + n0..ti * n + n0 + w_].copy_from_slice(&block[ti * w_..(ti + 1) * w_]);
        }
    }
    y
}

fn rmsnorm_row(x: &mut [f32], w: Option<&[u16]>, eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps;
    let inv = ms.powf(-0.5);
    for (i, v) in x.iter_mut().enumerate() {
        *v *= inv;
        if let Some(w) = w {
            *v *= bf(w[i]);
        }
    }
}
fn rmsnorm(x: &mut [f32], d: usize, w: Option<&[u16]>, eps: f32) {
    for r in x.chunks_mut(d) {
        rmsnorm_row(r, w, eps);
    }
}
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6_f32 * (x + 0.044715 * x * x * x)).tanh())
}

/// Embed one tokenized sequence; `emb` = its token-table rows (bf16 bits, [t, hidden]).
pub fn embed_one(w: &Weights, emb: &[u16]) -> Vec<f32> {
    let c = &w.cfg;
    let (d, p, nl) = (c.hidden, c.ple_dim, c.layers);
    let t = emb.len() / d;
    let scale = (d as f32).sqrt();
    let mut x: Vec<f32> = emb.iter().map(|&v| bf(v) * scale).collect();
    // per-layer inputs [t, nl, p]
    let mut ple = matmul(&x, t, d, &w.ple_w, nl * p);
    let ps = (d as f32).powf(-0.5);
    ple.iter_mut().for_each(|v| *v *= ps);
    rmsnorm(&mut ple, p, Some(&w.ple_norm), c.eps);
    let h = c.heads;
    for (li, l) in w.layers.iter().enumerate() {
        let (hd, kv) = (l.hd, l.kv);
        // attention
        let mut xn = x.clone();
        rmsnorm(&mut xn, d, Some(&l.n_in), c.eps);
        let qkv = matmul(&xn, t, d, &l.wqkv, (h + 2 * kv) * hd);
        let row = (h + 2 * kv) * hd;
        let mut q = vec![0f32; t * h * hd];
        let mut k = vec![0f32; t * kv * hd];
        let mut v = vec![0f32; t * kv * hd];
        let half = hd / 2;
        let inv: Vec<f32> = (0..half).map(|i| 1.0 / l.theta.powf((2 * i) as f32 / hd as f32)).collect();
        for ti in 0..t {
            for slot in 0..h + 2 * kv {
                let mut a = qkv[ti * row + slot * hd..ti * row + (slot + 1) * hd].to_vec();
                if slot < h + kv {
                    rmsnorm_row(&mut a, Some(if slot < h { &l.n_q } else { &l.n_k }), c.eps);
                    let mut r = vec![0f32; hd];
                    for i in 0..half {
                        let f = ti as f32 * inv[i];
                        let (s, co) = f.sin_cos();
                        r[i] = a[i] * co - a[i + half] * s;
                        r[i + half] = a[i + half] * co + a[i] * s;
                    }
                    a = r;
                } else {
                    rmsnorm_row(&mut a, None, c.eps);
                }
                let dst = if slot < h { &mut q[(ti * h + slot) * hd..][..hd] } else if slot < h + kv { &mut k[(ti * kv + slot - h) * hd..][..hd] } else { &mut v[(ti * kv + slot - h - kv) * hd..][..hd] };
                dst.copy_from_slice(&a);
            }
        }
        let mut att = vec![0f32; t * h * hd];
        let win = if l.full { i64::MAX } else { c.sliding_window as i64 };
        for hh in 0..h {
            let kh = hh / (h / kv);
            for qi in 0..t {
                let qr = &q[(qi * h + hh) * hd..][..hd];
                let mut sc: Vec<f32> = (0..t)
                    .map(|j| if (qi as i64 - j as i64).abs() > win { f32::NEG_INFINITY } else { qr.iter().zip(&k[(j * kv + kh) * hd..][..hd]).map(|(a, b)| a * b).sum() })
                    .collect();
                let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut s = 0.0;
                for e in sc.iter_mut() {
                    *e = (*e - m).exp();
                    s += *e;
                }
                let o = &mut att[(qi * h + hh) * hd..][..hd];
                for (j, e) in sc.iter().enumerate() {
                    let pj = e / s;
                    for (oo, vv) in o.iter_mut().zip(&v[(j * kv + kh) * hd..][..hd]) {
                        *oo += pj * vv;
                    }
                }
            }
        }
        let mut o = matmul(&att, t, h * hd, &l.wo, d);
        rmsnorm(&mut o, d, Some(&l.n_post_attn), c.eps);
        x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
        // mlp
        let mut xn = x.clone();
        rmsnorm(&mut xn, d, Some(&l.n_pre_ff), c.eps);
        let gu = matmul(&xn, t, d, &l.wgu, 2 * c.inter);
        let mut a = vec![0f32; t * c.inter];
        for ti in 0..t {
            for i in 0..c.inter {
                a[ti * c.inter + i] = gelu(gu[ti * 2 * c.inter + i]) * gu[ti * 2 * c.inter + c.inter + i];
            }
        }
        let mut m = matmul(&a, t, c.inter, &l.wdown, d);
        rmsnorm(&mut m, d, Some(&l.n_post_ff), c.eps);
        x.iter_mut().zip(&m).for_each(|(a, b)| *a += b);
        // per-layer-input block
        let g = matmul(&x, t, d, &l.wpg, p);
        let mut gp = vec![0f32; t * p];
        for ti in 0..t {
            for i in 0..p {
                gp[ti * p + i] = gelu(g[ti * p + i]) * ple[(ti * nl + li) * p + i];
            }
        }
        let mut pp = matmul(&gp, t, p, &l.wpp, d);
        rmsnorm(&mut pp, d, Some(&l.n_post_ple), c.eps);
        x.iter_mut().zip(&pp).for_each(|(a, b)| *a = (*a + b) * l.scalar);
    }
    rmsnorm(&mut x, d, Some(&w.final_norm), c.eps);
    let y = matmul(&x, t, d, &w.proj, c.out_dim);
    let mut e = vec![0f32; c.out_dim];
    for ti in 0..t {
        for i in 0..c.out_dim {
            e[i] += y[ti * c.out_dim + i];
        }
    }
    crate::l2norm(&mut e);
    e
}
