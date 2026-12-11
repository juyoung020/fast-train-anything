//! A3 training parts: fused MLP, gemm_lt, fused AdamW, Muon, PPO loss, GAE. CPU parity always;
//! GPU parity and microbenchmarks with FTA_GPU_TESTS=1.
mod common;
use common::*;
use fta_core::arena::{Arena, Buf};
use fta_core::gemm::{self, Epilogue, GemmLt, GemmSpec, LtHandle, Probe, Ty};
use fta_core::graph::Graph;
use fta_core::loss::{self, Autoreset, GaeIn, PpoCfg, PpoIn};
use fta_core::mlp::{Act, FusedMlp};
use fta_core::optim::{self, AdamHyper, FusedAdamW, Muon, MuonMat, MuonScale, MuonScratch};
use fta_core::stream::{Ctx, Stream};
use fta_core::types::*;

const PEAK_GBS: f64 = 896.0;

/// Tiny arena builder: declare, freeze, then fetch views by handle.
struct A {
    a: Arena,
    s: Stream,
}
fn build(ctx: &Ctx, f: impl FnOnce(&mut Arena)) -> A {
    let s = ctx.stream("t").unwrap();
    let mut a = Arena::new(ctx);
    a.set_redzones(false);
    f(&mut a);
    a.freeze(ctx, &s).unwrap();
    A { a, s }
}
fn rel_err(got: &[f32], want: &[f32]) -> f32 {
    let num: f64 = got.iter().zip(want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
    let den: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
    (num / den.max(1e-30)).sqrt() as f32
}

fn mlp_layers(dims: &[usize], seed: u64) -> Vec<(Vec<f32>, Vec<f32>)> {
    (0..dims.len() - 1)
        .map(|l| {
            let sc = 1.0 / (dims[l] as f32).sqrt();
            (randv(dims[l] * dims[l + 1], seed + l as u64).iter().map(|v| v * sc * 1.5).collect(), randv(dims[l + 1], seed + 100 + l as u64).iter().map(|v| v * 0.1).collect())
        })
        .collect()
}

#[test]
fn fused_mlp_cpu_backward_matches_finite_differences() {
    let ctx = cpu();
    let dims = [5, 12, 9, 3];
    let m = FusedMlp::new(&ctx, &dims, Act::Tanh, 4).unwrap();
    let mut p = m.pack(&mlp_layers(&dims, 1));
    let x = randv(4 * 5, 2);
    let dout = randv(4 * 3, 3);
    let loss = |p: &[f32]| -> f64 { m.forward_cpu(p, &x, 4, None, false).iter().zip(&dout).map(|(a, b)| (*a as f64) * (*b as f64)).sum() };
    let (g, _) = m.backward_cpu(&p, &x, 4, None, &dout, false);
    let lay = m.unpack(&g);
    for (l, (w, b)) in lay.iter().enumerate() {
        for &(is_w, j) in &[(true, 0usize), (true, w.len() - 1), (false, 0), (false, b.len() - 1)] {
            let off = if is_w { m.desc.woff[l] as usize + (j / dims[l]) * m.desc.pdim[l] as usize + j % dims[l] } else { m.desc.boff[l] as usize + j };
            let h = 1e-2f32;
            let o = p[off];
            p[off] = o + h;
            let a = loss(&p);
            p[off] = o - h;
            let c = loss(&p);
            p[off] = o;
            let fd = ((a - c) / (2.0 * h as f64)) as f32;
            let an = if is_w { w[j] } else { b[j] };
            assert!((fd - an).abs() < 2e-3 + 1e-2 * an.abs(), "layer {l} {} {j}: fd {fd} analytic {an}", if is_w { "W" } else { "b" });
        }
    }
}

#[test]
#[ignore = "gpu"]
fn fused_mlp_matches_cpu() {
    let Some(ctx) = gpu() else { return };
    for (dims, act, batch) in [(vec![4usize, 64, 64, 3], Act::Tanh, 1000usize), (vec![17, 128, 128, 7], Act::Relu, 97), (vec![33, 256, 256, 256, 19], Act::Tanh, 300)] {
        let m = FusedMlp::new(&ctx, &dims, act, batch).unwrap();
        let p = m.pack(&mlp_layers(&dims, 7));
        let x: Vec<f32> = randv(batch * dims[0], 8).iter().map(|v| v * 3.0).collect();
        let mean: Vec<f32> = randv(dims[0], 9).iter().map(|v| v * 0.5).collect();
        let inv: Vec<f32> = randv(dims[0], 10).iter().map(|v| 0.7 + 0.3 * v).collect();
        let nout = *dims.last().unwrap();
        let ld = nout + 1; // e.g. [logits | value] with an extra column
        let dout = randv(batch * nout, 11);
        let (mut bp, mut bq, mut bx, mut bo, mut bs, mut bd, mut bg, mut bw, mut bm, mut bi, mut bdx) = (None, None, None, None, None, None, None, None, None, None, None);
        let t = build(&ctx, |a| {
            bp = Some(a.alloc::<f32>("p", m.param_len()).unwrap());
            bq = Some(a.alloc::<bf16>("pq", m.param_len()).unwrap());
            bx = Some(a.alloc::<f32>("x", batch * dims[0]).unwrap());
            bo = Some(a.alloc::<f32>("o", batch * ld).unwrap());
            bs = Some(a.alloc::<bf16>("save", m.saved_len()).unwrap());
            bd = Some(a.alloc::<f32>("dout", batch * ld).unwrap());
            bg = Some(a.alloc::<f32>("g", m.param_len()).unwrap());
            bw = Some(a.alloc::<f32>("ws", m.ws_len(batch)).unwrap());
            bm = Some(a.alloc::<f32>("mean", dims[0]).unwrap());
            bi = Some(a.alloc::<f32>("inv", dims[0]).unwrap());
            bdx = Some(a.alloc::<f32>("dx", batch * dims[0]).unwrap());
        });
        let g = |b: Option<Buf<f32>>| t.a.get(b.unwrap());
        let (dp, dq, dx_, dov, dsave, ddout, dg, dws, dm, di, ddx) = (g(bp), t.a.get(bq.unwrap()), g(bx), g(bo), t.a.get(bs.unwrap()), g(bd), g(bg), g(bw), g(bm), g(bi), g(bdx));
        let s = &t.s;
        ctx.upload(s, dp, &p).unwrap();
        optim::to_bf16(&ctx, s, dp, dq).unwrap();
        ctx.upload(s, dx_, &x).unwrap();
        ctx.upload(s, dm, &mean).unwrap();
        ctx.upload(s, di, &inv).unwrap();
        let dpad: Vec<f32> = (0..batch).flat_map(|b| { let mut r = dout[b * nout..(b + 1) * nout].to_vec(); r.push(123.0); r }).collect();
        ctx.upload(s, ddout, &dpad).unwrap();
        let norm = Some((dm, di));
        m.forward(&ctx, s, dq, dp, dx_, batch, norm, dov, ld, Some(dsave)).unwrap();
        let out = ctx.download(s, dov).unwrap();
        let got: Vec<f32> = (0..batch).flat_map(|b| out[b * ld..b * ld + nout].to_vec()).collect();
        let want = m.forward_cpu(&p, &x, batch, Some((&mean, &inv)), true);
        let e = rel_err(&got, &want);
        assert!(e < 3e-3, "{dims:?} forward rel err {e}");
        // batch invariance: rows of a 37-row inference call are bitwise equal to the same rows of the full call
        m.forward(&ctx, s, dq, dp, dx_, 37.min(batch), norm, dov, ld, None).unwrap();
        let small = ctx.download(s, dov.slice(0, 37.min(batch) * ld)).unwrap();
        assert!(small.iter().zip(&out).all(|(a, b)| a.to_bits() == b.to_bits()), "rollout vs update rows differ");
        // backward (accumulates into grad: start from 1.0 to check `+=`)
        ctx.fill_u32(s, dg, 1.0f32.to_bits()).unwrap();
        m.backward(&ctx, s, dq, dp, dx_, norm, dsave, ddout, ld, batch, dg, dws, Some(ddx)).unwrap();
        let gg: Vec<f32> = ctx.download(s, dg).unwrap().iter().map(|v| v - 1.0).collect();
        let (gw, dxw) = m.backward_cpu(&p, &x, batch, Some((&mean, &inv)), &dout, true);
        let e = rel_err(&gg, &gw);
        assert!(e < 1e-2, "{dims:?} grad rel err {e}");
        for (l, ((w1, b1), (w2, b2))) in m.unpack(&gg).iter().zip(m.unpack(&gw)).enumerate() {
            assert!(rel_err(w1, &w2) < 2e-2 && rel_err(b1, &b2) < 2e-2, "layer {l}: W {} b {}", rel_err(w1, &w2), rel_err(b1, &b2));
        }
        let e = rel_err(&ctx.download(s, ddx).unwrap(), &dxw);
        assert!(e < 2e-2, "{dims:?} dx rel err {e}");
        // determinism: repeat backward, bitwise
        ctx.memset(s, dg, 0).unwrap();
        m.backward(&ctx, s, dq, dp, dx_, norm, dsave, ddout, ld, batch, dg, dws, None).unwrap();
        let g1 = ctx.download(s, dg).unwrap();
        ctx.memset(s, dg, 0).unwrap();
        m.backward(&ctx, s, dq, dp, dx_, norm, dsave, ddout, ld, batch, dg, dws, None).unwrap();
        assert_eq!(g1, ctx.download(s, dg).unwrap(), "backward not bitwise repeatable");
    }
}

#[test]
#[ignore = "gpu"]
fn fused_mlp_bench() {
    let Some(ctx) = gpu() else { return };
    let h = LtHandle::new(&ctx).unwrap();
    // achievable bf16 tensor throughput on this device: large cuBLASLt GEMM
    let n = 8192;
    let (mut ba, mut bb, mut bc, mut bw) = (None, None, None, None);
    let t = build(&ctx, |a| {
        ba = Some(a.alloc::<bf16>("a", n * n).unwrap());
        bb = Some(a.alloc::<bf16>("b", n * n).unwrap());
        bc = Some(a.alloc::<bf16>("c", n * n).unwrap());
        bw = Some(a.alloc::<u8>("ws", 32 << 20).unwrap());
    });
    let (da, db, dc, dw) = (t.a.get(ba.unwrap()), t.a.get(bb.unwrap()), t.a.get(bc.unwrap()), t.a.get(bw.unwrap()));
    ctx.memset(&t.s, da, 0).unwrap();
    ctx.memset(&t.s, db, 0).unwrap();
    let plan = GemmLt::plan(&ctx, &h, GemmSpec::bf16(n, n, n, false, Ty::Bf16, Epilogue::Default), Some(Probe { s: &t.s, a: da.ptr, b: db.ptr, c: dc.ptr, d: dc.ptr, ws: dw, topk: 4 }), None).unwrap();
    let ms = time_ms(&ctx, &t.s, 5, || plan.run(&ctx, &h, &t.s, 1.0, da.ptr, db.ptr, 0.0, dc.ptr, dc.ptr, None, dw).unwrap());
    let peak = 2.0 * (n as f64).powi(3) / ms / 1e9;
    bench_out("gemm_lt", &format!("bf16 8192^3 (fp32 acc), timed top-4 algo: {ms:.2} ms = {peak:.0} TFLOP/s (used as achievable tensor peak)"));
    drop(t);
    for (dims, batch) in [(vec![4usize, 64, 64, 3], 4096usize), (vec![64, 256, 256, 19], 16384), (vec![4, 64, 64, 3], 64)] {
        let m = FusedMlp::new(&ctx, &dims, Act::Tanh, batch).unwrap();
        let (mut bp, mut bq, mut bx, mut bo, mut bs, mut bg, mut bw) = (None, None, None, None, None, None, None);
        let t = build(&ctx, |a| {
            bp = Some(a.alloc::<f32>("p", m.param_len()).unwrap());
            bq = Some(a.alloc::<bf16>("pq", m.param_len()).unwrap());
            bx = Some(a.alloc::<f32>("x", batch * dims[0]).unwrap());
            bo = Some(a.alloc::<f32>("o", batch * 32).unwrap());
            bs = Some(a.alloc::<bf16>("save", m.saved_len()).unwrap());
            bg = Some(a.alloc::<f32>("g", m.param_len()).unwrap());
            bw = Some(a.alloc::<f32>("ws", m.ws_len(batch)).unwrap());
        });
        let (dp, dq, dx_, dov, dsave, dg, dws) = (t.a.get(bp.unwrap()), t.a.get(bq.unwrap()), t.a.get(bx.unwrap()), t.a.get(bo.unwrap()), t.a.get(bs.unwrap()), t.a.get(bg.unwrap()), t.a.get(bw.unwrap()));
        let flops: f64 = (0..dims.len() - 1).map(|l| 2.0 * (batch * dims[l] * dims[l + 1]) as f64).sum();
        let nout = *dims.last().unwrap();
        let fi = time_ms(&ctx, &t.s, 50, || m.forward(&ctx, &t.s, dq, dp, dx_, batch, None, dov, nout, None).unwrap());
        let ft = time_ms(&ctx, &t.s, 50, || m.forward(&ctx, &t.s, dq, dp, dx_, batch, None, dov, nout, Some(dsave)).unwrap());
        let bt = time_ms(&ctx, &t.s, 50, || m.backward(&ctx, &t.s, dq, dp, dx_, None, dsave, dov, nout, batch, dg, dws, None).unwrap());
        // the same step captured in a graph (what the runner does): launch overhead removed
        let g = Graph::capture(&ctx, &t.s, &t.a, |s| {
            m.forward(&ctx, s, dq, dp, dx_, batch, None, dov, nout, Some(dsave))?;
            m.backward(&ctx, s, dq, dp, dx_, None, dsave, dov, nout, batch, dg, dws, None)
        })
        .unwrap();
        let fb = time_ms(&ctx, &t.s, 50, || g.launch(&t.s).unwrap());
        bench_out(
            "fused_mlp",
            &format!(
                "{dims:?} tanh B={batch}: fwd(infer) {:.1} us = {:.1} TFLOP/s ({:.1}% of {peak:.0}); fwd(train) {:.1} us; bwd {:.1} us = {:.1} TFLOP/s; fwd+bwd in graph {:.1} us",
                fi * 1e3,
                flops / fi / 1e9,
                flops / fi / 1e9 / peak * 100.0,
                ft * 1e3,
                bt * 1e3,
                2.0 * flops / bt / 1e9,
                fb * 1e3
            ),
        );
    }
}

#[test]
#[ignore = "gpu"]
fn gemm_lt_matches_cpu() {
    let Some(ctx) = gpu() else { return };
    let h = LtHandle::new(&ctx).unwrap();
    let cache = std::env::temp_dir().join(format!("fta_lt_cache_{}.txt", std::process::id()));
    let _ = std::fs::remove_file(&cache);
    for (m, n, k, tb, epi) in [(64usize, 96usize, 128usize, false, Epilogue::ReluBias), (33, 70, 48, true, Epilogue::Bias), (128, 128, 64, true, Epilogue::GeluBias), (200, 64, 32, false, Epilogue::Default)] {
        let a: Vec<f32> = randv(m * k, 1).into_iter().map(rbf).collect();
        let b: Vec<f32> = randv(k * n, 2).into_iter().map(rbf).collect();
        let c = randv(m * n, 3);
        let bias = randv(n, 4);
        let (mut ba, mut bb, mut bc, mut bbias, mut bw) = (None, None, None, None, None);
        let t = build(&ctx, |ar| {
            ba = Some(ar.alloc::<bf16>("a", m * k).unwrap());
            bb = Some(ar.alloc::<bf16>("b", k * n).unwrap());
            bc = Some(ar.alloc::<f32>("c", m * n).unwrap());
            bbias = Some(ar.alloc::<f32>("bias", n).unwrap());
            bw = Some(ar.alloc::<u8>("ws", 4 << 20).unwrap());
        });
        let (da, db, dc, dbias, dw) = (t.a.get(ba.unwrap()), t.a.get(bb.unwrap()), t.a.get(bc.unwrap()), t.a.get(bbias.unwrap()), t.a.get(bw.unwrap()));
        let s = &t.s;
        ctx.upload(s, da, &a.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>()).unwrap();
        ctx.upload(s, db, &b.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>()).unwrap();
        ctx.upload(s, dbias, &bias).unwrap();
        let has_bias = matches!(epi, Epilogue::Bias | Epilogue::ReluBias | Epilogue::GeluBias);
        let mut spec = GemmSpec::bf16(m, n, k, tb, Ty::F32, epi);
        spec.ws_limit = 4 << 20;
        let p1 = GemmLt::plan(&ctx, &h, spec.clone(), None, Some(&cache)).unwrap();
        assert!(!p1.from_cache);
        let p2 = GemmLt::plan(&ctx, &h, spec, None, Some(&cache)).unwrap();
        assert!(p2.from_cache, "second plan must come from the cache file");
        // D = epi(A B + bias)
        ctx.upload(s, dc, &c).unwrap();
        p2.run(&ctx, &h, s, 1.0, da.ptr, db.ptr, 0.0, dc.ptr, dc.ptr, if has_bias { Some(dbias) } else { None }, dw).unwrap();
        let want = gemm::gemm_cpu(m, n, k, tb, 1.0, &a, &b, 0.0, &c, if has_bias { Some(&bias) } else { None }, epi);
        let e = rel_err(&ctx.download(s, dc).unwrap(), &want);
        assert!(e < 2e-3, "{m}x{n}x{k} {epi:?} rel err {e}");
        if epi == Epilogue::Default {
            // grad += A B (beta = 1 accumulate in place)
            ctx.upload(s, dc, &c).unwrap();
            p2.run(&ctx, &h, s, 1.0, da.ptr, db.ptr, 1.0, dc.ptr, dc.ptr, None, dw).unwrap();
            let want = gemm::gemm_cpu(m, n, k, tb, 1.0, &a, &b, 1.0, &c, None, epi);
            assert!(rel_err(&ctx.download(s, dc).unwrap(), &want) < 2e-3);
        }
    }
    let _ = std::fs::remove_file(&cache);
}

fn adam_case(n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    (randv(n, 1), randv(n, 2).iter().map(|v| v * 3.0).collect(), randv(n, 3).iter().map(|v| v * 0.1).collect(), randv(n, 4).iter().map(|v| v.abs() * 0.01).collect())
}

#[test]
fn adamw_cpu_skips_nonfinite() {
    let mut h = AdamHyper::new(1e-3, 0.9, 0.999, 1e-8, 0.0, 0.5);
    let (mut p, mut g, mut m, mut v) = adam_case(10);
    g[3] = f32::NAN;
    let p0 = p.clone();
    assert!(optim::adamw_cpu(&mut p, &mut g, &mut m, &mut v, None, &mut h));
    assert_eq!(p, p0);
    assert_eq!((h.step, h.skipped), (0, 1));
}

#[test]
#[ignore = "gpu"]
fn adamw_matches_cpu_formula() {
    let Some(ctx) = gpu() else { return };
    for &n in &[1usize, 7, 1000, 123_457, 4_000_001] {
        let opt = FusedAdamW::new(&ctx, n);
        let (p, g, m, v) = adam_case(n);
        let (mut bp, mut bg, mut bm, mut bv, mut bq, mut bh, mut bw, mut bc) = (None, None, None, None, None, None, None, None);
        let t = build(&ctx, |a| {
            bp = Some(a.alloc::<f32>("p", n).unwrap());
            bg = Some(a.alloc::<f32>("g", n).unwrap());
            bm = Some(a.alloc::<f32>("m", n).unwrap());
            bv = Some(a.alloc::<f32>("v", n).unwrap());
            bq = Some(a.alloc::<bf16>("pq", n).unwrap());
            bh = Some(a.alloc::<AdamHyper>("h", 1).unwrap());
            bw = Some(a.alloc::<f32>("ws", opt.ws_len()).unwrap());
            bc = Some(a.alloc::<StepCtl>("ctl", 1).unwrap());
        });
        let (dp, dg, dm, dv, dq, dh, dw, dc) = (t.a.get(bp.unwrap()), t.a.get(bg.unwrap()), t.a.get(bm.unwrap()), t.a.get(bv.unwrap()), t.a.get(bq.unwrap()), t.a.get(bh.unwrap()), t.a.get(bw.unwrap()), t.a.get(bc.unwrap()));
        let s = &t.s;
        let mut hh = AdamHyper::new(3e-3, 0.9, 0.999, 1e-8, 0.01, 0.5);
        hh.anneal = 10;
        hh.step = 2;
        for (d, x) in [(dp, &p), (dg, &g), (dm, &m), (dv, &v)] {
            ctx.upload(s, d, x).unwrap();
        }
        ctx.upload(s, dh, &[hh]).unwrap();
        // two steps inside one captured graph replayed twice: lr schedule and bias correction must
        // advance from the device step counter
        let graph = Graph::capture(&ctx, s, &t.a, |s| opt.step(&ctx, s, dp, dg, dm, dv, Some(dq), dh, dw, Some(dc))).unwrap();
        let (mut cp, mut cg, mut cm, mut cv) = (p.clone(), g.clone(), m.clone(), v.clone());
        let mut cq = vec![bf16::default(); n];
        for it in 0..2 {
            if it == 1 {
                ctx.upload(s, dg, &g).unwrap(); // fresh grads (step zeroed them)
                cg = g.clone();
            }
            graph.launch(s).unwrap();
            optim::adamw_cpu(&mut cp, &mut cg, &mut cm, &mut cv, Some(&mut cq), &mut hh);
        }
        let hd = ctx.download(s, dh).unwrap()[0];
        assert_eq!(hd.step, 4, "device step counter");
        assert!((hd.last_norm - hh.last_norm).abs() <= 1e-4 * hh.last_norm, "norm {} vs {}", hd.last_norm, hh.last_norm);
        let gp = ctx.download(s, dp).unwrap();
        let worst = gp.iter().zip(&cp).map(|(a, b)| (a - b).abs() / (1e-6 + b.abs())).fold(0f32, f32::max);
        assert!(worst < 1e-4, "n={n} params rel err {worst}");
        assert!(ctx.download(s, dg).unwrap().iter().all(|&x| x == 0.0), "grad zeroed");
        let q = ctx.download(s, dq).unwrap();
        assert!(q.iter().zip(&gp).all(|(a, b)| *a == bf16::from_f32(*b)), "bf16 copy = cast of new params");
        // determinism of the grid-barrier norm
        ctx.upload(s, dg, &g).unwrap();
        graph.launch(s).unwrap();
        let n1 = ctx.download(s, dh).unwrap()[0].last_norm;
        ctx.upload(s, dg, &g).unwrap();
        graph.launch(s).unwrap();
        assert_eq!(n1.to_bits(), ctx.download(s, dh).unwrap()[0].last_norm.to_bits());
        // non-finite: skipped on device, flagged in ctl
        let mut g2 = g.clone();
        g2[n / 2] = f32::INFINITY;
        ctx.upload(s, dg, &g2).unwrap();
        let before = ctx.download(s, dp).unwrap();
        graph.launch(s).unwrap();
        assert_eq!(ctx.download(s, dp).unwrap(), before);
        assert_eq!(ctx.download(s, dc).unwrap()[0].nonfinite, 1);
        assert_eq!(ctx.download(s, dh).unwrap()[0].skipped, 1);
        if n == 4_000_001 {
            let ms = time_ms(&ctx, s, 20, || graph.launch(s).unwrap());
            let bytes = n as f64 * (4.0 * 4.0 + 4.0 * 4.0 + 2.0);
            let gbs = bytes / ms / 1e6;
            bench_out("fused_adamw", &format!("4M params, 1 kernel (norm+clip+AdamW+bf16 copy+zero grad): {:.1} us, {gbs:.0} GB/s = {:.0}% of {PEAK_GBS} (34 B/param minimum traffic)", ms * 1e3, gbs / PEAK_GBS * 100.0));
        }
    }
}

#[test]
#[ignore = "gpu"]
fn muon_matches_cpu() {
    let Some(ctx) = gpu() else { return };
    let h = LtHandle::new(&ctx).unwrap();
    let mats = vec![MuonMat { offset: 0, rows: 64, cols: 128 }, MuonMat { offset: 64 * 128, rows: 96, cols: 32 }];
    let n = 64 * 128 + 96 * 32;
    let muon = Muon::new(&ctx, &h, mats.clone(), optim::ns::quintic(5), 0.95, true, 0.02, 0.01, MuonScale::Keller).unwrap();
    let (e, ss) = muon.scratch_len();
    let p = randv(n, 1);
    let g = randv(n, 2);
    let mo = randv(n, 3).iter().map(|v| v * 0.1).collect::<Vec<_>>();
    let mut bufs = vec![];
    let t = build(&ctx, |a| {
        for (name, len) in [("p", n), ("g", n), ("m", n), ("u", e), ("sumsq", 1), ("rws", fta_core::reduce::workspace_len(e))] {
            bufs.push(a.alloc::<f32>(name, len).unwrap());
        }
        bufs.push(a.alloc::<f32>("dummy", 1).unwrap());
    });
    let mut t2 = Arena::new(&ctx);
    let bx = t2.alloc::<bf16>("x", e).unwrap();
    let bx2 = t2.alloc::<bf16>("x2", e).unwrap();
    let ba = t2.alloc::<bf16>("a", ss).unwrap();
    let bb = t2.alloc::<bf16>("b", ss).unwrap();
    let bq = t2.alloc::<bf16>("pq", n).unwrap();
    let bw = t2.alloc::<u8>("lt", 32 << 20).unwrap();
    t2.freeze(&ctx, &t.s).unwrap();
    let v = |i: usize| t.a.get(bufs[i]);
    let s = &t.s;
    ctx.upload(s, v(0), &p).unwrap();
    ctx.upload(s, v(1), &g).unwrap();
    ctx.upload(s, v(2), &mo).unwrap();
    let sc = MuonScratch { u: v(3), sumsq: v(4), red_ws: v(5), x: t2.get(bx), x2: t2.get(bx2), a: t2.get(ba), b: t2.get(bb), lt_ws: t2.get(bw) };
    muon.step(&ctx, &h, s, v(0), v(1), v(2), Some(t2.get(bq)), &sc).unwrap();
    let gp = ctx.download(s, v(0)).unwrap();
    let (mut cp, mut cg, mut cm) = (p.clone(), g.clone(), mo.clone());
    for m in &mats {
        let r = m.offset..m.offset + m.rows * m.cols;
        optim::muon_cpu(&mut cp[r.clone()], &mut cg[r.clone()], &mut cm[r.clone()], m.rows, m.cols, &muon.coeffs, 0.95, true, 0.02, 0.01, muon.lr_scale(m));
    }
    // compare the update direction (bf16 NS iterations: few-% agreement is the expected precision)
    let du: Vec<f32> = gp.iter().zip(&p).map(|(a, b)| a - b).collect();
    let dc: Vec<f32> = cp.iter().zip(&p).map(|(a, b)| a - b).collect();
    let e = rel_err(&du, &dc);
    assert!(e < 5e-2, "muon update rel err {e}");
    assert!(rel_err(&ctx.download(s, v(2)).unwrap(), &cm) < 1e-6, "momentum");
    // orthogonality: NS output has singular values near 1 -> update rows have similar norms
    let ms = time_ms(&ctx, s, 10, || muon.step(&ctx, &h, s, v(0), v(1), v(2), Some(t2.get(bq)), &sc).unwrap());
    bench_out("muon", &format!("2 matrices (64x128, 96x32), 5 NS iterations: {:.1} us per step (launch-bound at this size)", ms * 1e3));
}

#[test]
fn ppo_loss_cpu_grad_matches_finite_differences() {
    let (b, a) = (5usize, 4usize);
    let ld = a + 1;
    let out = randv(b * ld, 1);
    let act: Vec<i32> = (0..b as i32).map(|i| i % a as i32).collect();
    let old: Vec<f32> = randv(b, 2).iter().map(|v| v * 0.3 - 1.4).collect();
    let adv = randv(b, 3);
    let ret = randv(b, 4);
    let ov = randv(b, 5);
    let c = PpoCfg { b: b as i32, a: a as i32, ld: ld as i32, clip: 0.2, vclip: 0.3, vf_coef: 0.5, ent_coef: 0.01, symmetric_clip: 0, norm_adv: 0 };
    let (_, d) = loss::ppo_loss_cpu(&c, &out, &act, &old, &adv, &ret, Some(&ov), None);
    for k in 0..out.len() {
        let mut o = out.clone();
        let h = 1e-3;
        o[k] += h;
        let lp = loss::ppo_loss_cpu(&c, &o, &act, &old, &adv, &ret, Some(&ov), None).0[0] as f64;
        o[k] -= 2.0 * h;
        let lm = loss::ppo_loss_cpu(&c, &o, &act, &old, &adv, &ret, Some(&ov), None).0[0] as f64;
        let fd = ((lp - lm) / (2.0 * h as f64)) as f32;
        assert!((fd - d[k]).abs() < 2e-3, "dout[{k}] fd {fd} analytic {}", d[k]);
    }
}

#[test]
#[ignore = "gpu"]
fn ppo_loss_matches_cpu() {
    let Some(ctx) = gpu() else { return };
    for (b, a, vclip, sym, norm) in [(1000usize, 2usize, 0.2f32, 0, 1), (333, 18, 0.0, 1, 0), (64, 70, 0.5, 0, 1)] {
        let ld = a + 1;
        let out: Vec<f32> = randv(b * ld, 1).iter().map(|v| v * 3.0).collect();
        let act: Vec<i32> = randv(b, 2).iter().map(|v| (((v + 1.0) * 0.5 * a as f32) as i32).min(a as i32 - 1)).collect();
        let old: Vec<f32> = randv(b, 3).iter().map(|v| v * 0.5 - (a as f32).ln()).collect();
        let adv: Vec<f32> = randv(b, 4).iter().map(|v| v * 2.0 + 0.3).collect();
        let ret = randv(b, 5);
        let ov = randv(b, 6);
        let c = PpoCfg { b: b as i32, a: a as i32, ld: ld as i32, clip: 0.2, vclip, vf_coef: 0.5, ent_coef: 0.01, symmetric_clip: sym, norm_adv: norm };
        let mut bufs = vec![];
        let mut bact = None;
        let t = build(&ctx, |ar| {
            for (nm, len) in [("out", b * ld), ("old", b), ("adv", b), ("ret", b), ("ov", b), ("st", 3), ("dout", b * ld), ("ws", loss::ppo_ws_len(b)), ("stats", 6), ("rws", fta_core::reduce::workspace_len(b))] {
                bufs.push(ar.alloc::<f32>(nm, len).unwrap());
            }
            bact = Some(ar.alloc::<i32>("act", b).unwrap());
        });
        let v = |i: usize| t.a.get(bufs[i]);
        let s = &t.s;
        for (i, x) in [(0, &out), (1, &old), (2, &adv), (3, &ret), (4, &ov)] {
            ctx.upload(s, v(i), x).unwrap();
        }
        ctx.upload(s, t.a.get(bact.unwrap()), &act).unwrap();
        fta_core::reduce::moments(&ctx, s, v(2), v(5), v(9)).unwrap();
        let st = ctx.download(s, v(5)).unwrap();
        let inp = PpoIn { out: v(0), act: t.a.get(bact.unwrap()), old_logp: v(1), adv: v(2), ret: v(3), old_v: v(4), adv_stats: v(5) };
        loss::ppo_loss(&ctx, s, &c, &inp, v(6), v(7), v(8), None).unwrap();
        let (ws, wd) = loss::ppo_loss_cpu(&c, &out, &act, &old, &adv, &ret, Some(&ov), Some(&st));
        let gs = ctx.download(s, v(8)).unwrap();
        for k in 0..6 {
            assert!((gs[k] - ws[k]).abs() <= 1e-4 * (1.0 + ws[k].abs()), "stat {k}: {} vs {}", gs[k], ws[k]);
        }
        let gd = ctx.download(s, v(6)).unwrap();
        let worst = gd.iter().zip(&wd).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(worst < 1e-6, "B={b} A={a}: dout max abs err {worst}");
        if b == 1000 {
            let ms = time_ms(&ctx, s, 50, || loss::ppo_loss(&ctx, s, &c, &inp, v(6), v(7), v(8), None).unwrap());
            bench_out("ppo_loss", &format!("B=1000 A=2 (CartPole minibatch): {:.1} us incl. stats reduce (2 launches, launch-bound)", ms * 1e3));
        }
    }
    // bandwidth case
    let (b, a) = (1 << 20, 18);
    let ld = a + 1;
    let mut bufs = vec![];
    let mut bact = None;
    let t = build(&ctx, |ar| {
        for (nm, len) in [("out", b * ld), ("old", b), ("adv", b), ("ret", b), ("dout", b * ld), ("ws", loss::ppo_ws_len(b)), ("stats", 6)] {
            bufs.push(ar.alloc::<f32>(nm, len).unwrap());
        }
        bact = Some(ar.alloc::<i32>("act", b).unwrap());
    });
    let v = |i: usize| t.a.get(bufs[i]);
    ctx.memset(&t.s, v(0), 0).unwrap();
    ctx.memset(&t.s, t.a.get(bact.unwrap()), 0).unwrap();
    let c = PpoCfg { b: b as i32, a: a as i32, ld: ld as i32, clip: 0.2, vclip: 0.0, vf_coef: 0.5, ent_coef: 0.01, symmetric_clip: 0, norm_adv: 0 };
    let inp = PpoIn { out: v(0), act: t.a.get(bact.unwrap()), old_logp: v(1), adv: v(2), ret: v(3), old_v: Dev::null(), adv_stats: Dev::null() };
    let ms = time_ms(&ctx, &t.s, 20, || loss::ppo_loss(&ctx, &t.s, &c, &inp, v(4), v(5), v(6), None).unwrap());
    let bytes = (b * (2 * ld * 4 + 4 * 4)) as f64;
    bench_out("ppo_loss", &format!("B=1M A=18: {:.1} us, {:.0} GB/s = {:.0}% of {PEAK_GBS} (logits read once + dlogits written)", ms * 1e3, bytes / ms / 1e6, bytes / ms / 1e6 / PEAK_GBS * 100.0));
}

#[test]
#[ignore = "gpu"]
fn gae_matches_cpu_bitwise() {
    let Some(ctx) = gpu() else { return };
    for &(t_, b) in &[(128usize, 4096usize), (5, 3), (512, 64)] {
        for mode in [Autoreset::SameStep, Autoreset::NextStep] {
            let n = t_ * b;
            let r = randv(n, 1);
            let v = randv(n, 2);
            let lv = randv(b, 3);
            let term: Vec<u8> = randv(n, 4).iter().map(|x| (*x > 0.95) as u8).collect();
            let trunc: Vec<u8> = randv(n, 5).iter().map(|x| (*x > 0.97) as u8).collect();
            let tv = randv(n, 6);
            let nd: Vec<u8> = randv(b, 7).iter().map(|x| (*x > 0.9) as u8).collect();
            let (mut bf, mut bu) = (vec![], vec![]);
            let tt = build(&ctx, |ar| {
                for (nm, len) in [("r", n), ("v", n), ("lv", b), ("tv", n), ("adv", n), ("ret", n)] {
                    bf.push(ar.alloc::<f32>(nm, len).unwrap());
                }
                for (nm, len) in [("term", n), ("trunc", n), ("nd", b)] {
                    bu.push(ar.alloc::<u8>(nm, len).unwrap());
                }
            });
            let f = |i: usize| tt.a.get(bf[i]);
            let u = |i: usize| tt.a.get(bu[i]);
            let s = &tt.s;
            for (i, x) in [(0, &r), (1, &v), (2, &lv), (3, &tv)] {
                ctx.upload(s, f(i), x).unwrap();
            }
            for (i, x) in [(0, &term), (1, &trunc), (2, &nd)] {
                ctx.upload(s, u(i), x).unwrap();
            }
            let same = mode == Autoreset::SameStep;
            let gi = GaeIn { rewards: f(0), values: f(1), last_value: f(2), term: u(0), trunc: if same { u(1) } else { Dev::null() }, trunc_value: if same { f(3) } else { Dev::null() }, next_done: u(2) };
            loss::gae(&ctx, s, &gi, f(4), f(5), t_, b, 0.99, 0.95, mode).unwrap();
            let (mut wa, mut wr) = (vec![0f32; n], vec![0f32; n]);
            loss::gae_cpu(&r, &v, &lv, &term, if same { Some(&trunc) } else { None }, if same { Some(&tv) } else { None }, Some(&nd), &mut wa, &mut wr, t_, b, 0.99, 0.95, mode);
            assert_eq!(ctx.download(s, f(4)).unwrap(), wa, "adv T={t_} B={b} {mode:?}");
            assert_eq!(ctx.download(s, f(5)).unwrap(), wr, "ret");
            if t_ == 128 && b == 4096 && same {
                let ms = time_ms(&ctx, s, 50, || loss::gae(&ctx, s, &gi, f(4), f(5), t_, b, 0.99, 0.95, mode).unwrap());
                let bytes = (n * (4 * 5 + 2)) as f64;
                bench_out("gae", &format!("T=128 B=4096 (one launch, thread per env): {:.1} us, {:.0} GB/s = {:.0}% of {PEAK_GBS} (L2-resident at this size)", ms * 1e3, bytes / ms / 1e6, bytes / ms / 1e6 / PEAK_GBS * 100.0));
            }
        }
    }
}
