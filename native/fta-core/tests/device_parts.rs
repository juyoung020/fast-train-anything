//! A2 device parts: tile, reduce, scan, philox (+ injected rng). CPU parity always; GPU parity and
//! microbenchmarks with FTA_GPU_TESTS=1.
mod common;
use common::*;
use fta_core::arena::Arena;
use fta_core::philox::*;
use fta_core::reduce::{self, Op};
use fta_core::scan::{self, ScanPath};
use fta_core::stream::Ctx;
use fta_core::tile::{self, Policy};
use fta_core::types::*;

/// Datasheet DRAM bandwidth of the target (RTX 5070 Ti: 256-bit GDDR7 @ 28 Gbps).
const PEAK_GBS: f64 = 896.0;

fn arena_with<F: FnOnce(&mut Arena)>(ctx: &Ctx, f: F) -> (Arena, fta_core::stream::Stream) {
    let s = ctx.stream("t").unwrap();
    let mut a = Arena::new(ctx);
    a.set_redzones(false);
    f(&mut a);
    a.freeze(ctx, &s).unwrap();
    (a, s)
}

#[test]
fn philox_kat() {
    // Random123 kat_vectors, philox4x32_10
    assert_eq!(philox4x32([0, 0, 0, 0], [0, 0]), [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]);
    assert_eq!(philox4x32([0xffffffff; 4], [0xffffffff; 2]), [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]);
    assert_eq!(philox4x32([0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344], [0xa4093822, 0x299f31d0]), [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1]);
}

#[test]
fn philox_index_derived_independent_of_n_env() {
    let mut a = vec![0f32; 8 * 6];
    let mut b = vec![0f32; 3 * 6];
    philox_fill_cpu(&mut a, 8, 6, 42, site_id("reset.uniform"), 7, Dist::Uniform);
    philox_fill_cpu(&mut b, 3, 6, 42, site_id("reset.uniform"), 7, Dist::Uniform);
    assert_eq!(&a[..18], &b[..]);
    assert!(a.iter().all(|&x| (0.0..1.0).contains(&x)));
}

#[test]
#[ignore = "gpu"]
fn philox_gpu_matches_cpu() {
    let Some(ctx) = gpu() else { return };
    let (n_env, k) = (1000, 7);
    let mut bu = None;
    let mut bn = None;
    let mut bc = None;
    let (a, s) = arena_with(&ctx, |a| {
        bu = Some(a.alloc::<f32>("u", n_env * k).unwrap());
        bn = Some(a.alloc::<f32>("n", n_env * k).unwrap());
        bc = Some(a.alloc::<StepCtl>("ctl", 1).unwrap());
    });
    let (u, nn, ctl) = (a.get(bu.unwrap()), a.get(bn.unwrap()), a.get(bc.unwrap()));
    ctx.upload(&s, ctl, &[StepCtl { step: 5, ..Default::default() }]).unwrap();
    philox_fill(&ctx, &s, u, n_env, k, 0xDEADBEEF12345, 99, StepSrc::Device(ctl, 2), Dist::Uniform).unwrap();
    philox_fill(&ctx, &s, nn, n_env, k, 0xDEADBEEF12345, 99, StepSrc::Host(7), Dist::Normal).unwrap();
    let mut cu = vec![0f32; n_env * k];
    let mut cn = vec![0f32; n_env * k];
    philox_fill_cpu(&mut cu, n_env, k, 0xDEADBEEF12345, 99, 7, Dist::Uniform);
    philox_fill_cpu(&mut cn, n_env, k, 0xDEADBEEF12345, 99, 7, Dist::Normal);
    assert_eq!(ctx.download(&s, u).unwrap(), cu, "uniform bitwise");
    let gn = ctx.download(&s, nn).unwrap();
    let worst = gn.iter().zip(&cn).map(|(a, b)| (a - b).abs() / (1.0 + b.abs())).fold(0f32, f32::max);
    assert!(worst < 2e-5, "normal rel err {worst}");
    let mean = gn.iter().sum::<f32>() / gn.len() as f32;
    let var = gn.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / gn.len() as f32;
    assert!(mean.abs() < 0.05 && (var - 1.0).abs() < 0.05, "N(0,1)? mean {mean} var {var}");
    // bench
    let n = 1 << 24;
    let (b2, s2) = arena_with(&ctx, |a| {
        bu = Some(a.alloc::<f32>("big", n).unwrap());
    });
    let big = b2.get(bu.unwrap());
    let ms = time_ms(&ctx, &s2, 20, || philox_fill(&ctx, &s2, big, n / 4, 4, 1, 2, StepSrc::Host(3), Dist::Uniform).unwrap());
    let gbs = n as f64 * 4.0 / ms / 1e6;
    bench_out("philox", &format!("uniform fill 16M f32: {:.3} ms, {:.0} GB/s write = {:.0}% of {PEAK_GBS} GB/s DRAM, {:.1} Gsamples/s", ms, gbs, gbs / PEAK_GBS * 100.0, n as f64 / ms / 1e6));
}

#[test]
#[ignore = "gpu"]
fn injected_rng_serves_records_by_device_step() {
    let Some(ctx) = gpu() else { return };
    let (n, calls) = (10usize, 3usize);
    let rec: Vec<f32> = (0..n * calls).map(|i| i as f32).collect();
    let (mut bt, mut bo, mut bc) = (None, None, None);
    let (a, s) = arena_with(&ctx, |a| {
        bt = Some(a.alloc::<f32>("table", n * calls).unwrap());
        bo = Some(a.alloc::<f32>("out", n).unwrap());
        bc = Some(a.alloc::<StepCtl>("ctl", 1).unwrap());
    });
    let (t, o, c) = (a.get(bt.unwrap()), a.get(bo.unwrap()), a.get(bc.unwrap()));
    ctx.upload(&s, t, &rec).unwrap();
    let rng = Rng::Injected(InjectedRng { sites: vec![(site_id("act.sample"), "act.sample".into(), t, calls)] });
    for step in 0..4u64 {
        ctx.upload(&s, c, &[StepCtl { step, ..Default::default() }]).unwrap();
        rng.fill(&ctx, &s, o, n, 1, site_id("act.sample"), StepSrc::Device(c, 0), Dist::Uniform).unwrap();
        let r = (step as usize).min(calls - 1);
        assert_eq!(ctx.download(&s, o).unwrap(), rec[r * n..(r + 1) * n]);
    }
    assert!(rng.fill(&ctx, &s, o, n, 1, 12345, StepSrc::Host(0), Dist::Uniform).is_err());
}

#[test]
fn deterministic_reduce_cpu_tree_is_order_sensitive() {
    // the CPU reference must follow the tree, not a naive sum: check a case where they differ
    let x: Vec<f32> = (0..50_000).map(|i| ((i * 7919) % 1000) as f32 * 1e-3 + 1e4 * ((i % 3 == 0) as i32 as f32)).collect();
    let naive: f32 = x.iter().sum();
    let tree = reduce::reduce_cpu(Op::Sum, &x, None);
    let exact: f64 = x.iter().map(|&v| v as f64).sum();
    assert!(((tree as f64) - exact).abs() <= ((naive as f64) - exact).abs() + 1.0, "tree {tree} naive {naive} exact {exact}");
}

#[test]
#[ignore = "gpu"]
fn deterministic_reduce_bitwise_repeatable() {
    let Some(ctx) = gpu() else { return };
    for &n in &[1usize, 255, 2048, 2049, 100_003, 3_000_000] {
        let x = randv(n, n as u64);
        let y = randv(n, 7 + n as u64);
        let (mut bx, mut by, mut bo, mut bw) = (None, None, None, None);
        let (a, s) = arena_with(&ctx, |a| {
            bx = Some(a.alloc::<f32>("x", n).unwrap());
            by = Some(a.alloc::<f32>("y", n).unwrap());
            bo = Some(a.alloc::<f32>("o", 4).unwrap());
            bw = Some(a.alloc::<f32>("ws", reduce::workspace_len(n)).unwrap());
        });
        let (dx, dy, o, ws) = (a.get(bx.unwrap()), a.get(by.unwrap()), a.get(bo.unwrap()), a.get(bw.unwrap()));
        ctx.upload(&s, dx, &x).unwrap();
        ctx.upload(&s, dy, &y).unwrap();
        for op in [Op::Sum, Op::SumSq, Op::AbsMax, Op::Dot] {
            let yy = if op == Op::Dot { dy } else { Dev::null() };
            let mut seen = vec![];
            for _ in 0..3 {
                reduce::reduce(&ctx, &s, op, dx, yy, o, ws, true).unwrap();
                seen.push(ctx.download(&s, o).unwrap()[0].to_bits());
            }
            let cpu = reduce::reduce_cpu(op, &x, if op == Op::Dot { Some(&y) } else { None });
            assert!(seen.iter().all(|&b| b == seen[0]), "{op:?} n={n} not repeatable");
            assert_eq!(f32::from_bits(seen[0]).to_bits(), cpu.to_bits(), "{op:?} n={n} gpu {} cpu {cpu}", f32::from_bits(seen[0]));
            // fast mode within tolerance
            reduce::reduce(&ctx, &s, op, dx, yy, o, ws, false).unwrap();
            let f = ctx.download(&s, o).unwrap()[0];
            assert!((f - cpu).abs() <= 1e-4 * (1.0 + cpu.abs()), "{op:?} fast {f} vs {cpu}");
        }
        // moments
        reduce::moments(&ctx, &s, dx, o, ws).unwrap();
        let m = ctx.download(&s, o).unwrap();
        let r = reduce::moments_cpu(&x);
        assert_eq!(m[0], r[0]);
        assert!((m[1] - r[1]).abs() < 1e-5 && (m[2] - r[2]).abs() <= 1e-4 * r[2].abs().max(1.0), "moments {m:?} vs {r:?}");
    }
    // rows: batch invariance (row result independent of row count)
    let (rows, cols) = (37, 5000);
    let x = randv(rows * cols, 3);
    let (mut bx, mut bo) = (None, None);
    let (a, s) = arena_with(&ctx, |a| {
        bx = Some(a.alloc::<f32>("x", rows * cols).unwrap());
        bo = Some(a.alloc::<f32>("o", rows).unwrap());
    });
    let (dx, o) = (a.get(bx.unwrap()), a.get(bo.unwrap()));
    ctx.upload(&s, dx, &x).unwrap();
    reduce::reduce_rows(&ctx, &s, Op::SumSq, dx, Dev::null(), rows, cols, o).unwrap();
    let all = ctx.download(&s, o).unwrap();
    reduce::reduce_rows(&ctx, &s, Op::SumSq, dx, Dev::null(), 5, cols, o).unwrap();
    let few = ctx.download(&s, o.slice(0, 5)).unwrap();
    assert_eq!(&all[..5], &few[..]);
    for r in 0..rows {
        assert_eq!(all[r].to_bits(), reduce::reduce_row_cpu(Op::SumSq, &x[r * cols..(r + 1) * cols], None).to_bits());
    }
    // bench: 64M floats
    let n = 1 << 26;
    let (mut bx, mut bo, mut bw) = (None, None, None);
    let (a, s) = arena_with(&ctx, |a| {
        bx = Some(a.alloc::<f32>("x", n).unwrap());
        bo = Some(a.alloc::<f32>("o", 1).unwrap());
        bw = Some(a.alloc::<f32>("ws", reduce::workspace_len(n)).unwrap());
    });
    let (dx, o, ws) = (a.get(bx.unwrap()), a.get(bo.unwrap()), a.get(bw.unwrap()));
    ctx.memset(&s, dx, 0).unwrap();
    for det in [true, false] {
        let ms = time_ms(&ctx, &s, 20, || reduce::reduce(&ctx, &s, Op::Sum, dx, Dev::null(), o, ws, det).unwrap());
        let gbs = n as f64 * 4.0 / ms / 1e6;
        bench_out("reduce", &format!("sum 64M f32 det={det}: {ms:.3} ms, {gbs:.0} GB/s = {:.0}% of {PEAK_GBS} GB/s", gbs / PEAK_GBS * 100.0));
    }
}

#[test]
fn tile_roundtrip_any_alignment_cpu() {
    let ctx = cpu();
    let n = 1000;
    let src: Vec<u8> = (0..n).map(|i| (i * 31 % 251) as u8).collect();
    let (mut bs, mut bd) = (None, None);
    let (a, s) = arena_with(&ctx, |a| {
        bs = Some(a.alloc::<u8>("s", n + 64).unwrap());
        bd = Some(a.alloc::<u8>("d", n + 64).unwrap());
    });
    let (ds, dd) = (a.get(bs.unwrap()), a.get(bd.unwrap()));
    ctx.upload(&s, ds, &src).unwrap();
    for so in 0..17 {
        for d0 in 0..17 {
            let len = n - 40;
            ctx.memset(&s, dd, 0).unwrap();
            tile::copy(&ctx, &s, dd.slice(d0, len), ds.slice(so, len), Policy::Default).unwrap();
            assert_eq!(ctx.download(&s, dd.slice(d0, len)).unwrap(), src[so..so + len]);
        }
    }
}

#[test]
#[ignore = "gpu"]
fn tile_roundtrip_any_alignment() {
    let Some(ctx) = gpu() else { return };
    let n = 70_000;
    let src: Vec<u8> = (0..n).map(|i| (i * 31 % 251) as u8).collect();
    let (mut bs, mut bd) = (None, None);
    let (a, s) = arena_with(&ctx, |a| {
        bs = Some(a.alloc::<u8>("s", n + 64).unwrap());
        bd = Some(a.alloc::<u8>("d", n + 64).unwrap());
    });
    let (ds, dd) = (a.get(bs.unwrap()), a.get(bd.unwrap()));
    ctx.upload(&s, ds, &src).unwrap();
    for so in 0..17 {
        for d0 in 0..17 {
            for &len in &[0usize, 1, 15, 16, 17, 33, 1000, n - 40] {
                for pol in [Policy::Default, Policy::Cs, Policy::NoAllocate, Policy::EvictFirst] {
                    ctx.memset(&s, dd, 0xEE).unwrap();
                    tile::copy(&ctx, &s, dd.slice(d0, len), ds.slice(so, len), pol).unwrap();
                    let got = ctx.download(&s, dd).unwrap();
                    assert_eq!(&got[d0..d0 + len], &src[so..so + len], "so={so} d0={d0} len={len} {pol:?}");
                    assert!(got[..d0].iter().all(|&b| b == 0xEE) && got[d0 + len..].iter().all(|&b| b == 0xEE), "wrote outside so={so} d0={d0} len={len}");
                }
            }
        }
    }
    // transpose (swizzled smem tile)
    let (r, c) = (333, 517);
    let m = randv(r * c, 9);
    let (mut bi, mut bo) = (None, None);
    let (a2, s2) = arena_with(&ctx, |a| {
        bi = Some(a.alloc::<f32>("i", r * c).unwrap());
        bo = Some(a.alloc::<f32>("o", r * c).unwrap());
    });
    let (di, dout) = (a2.get(bi.unwrap()), a2.get(bo.unwrap()));
    ctx.upload(&s2, di, &m).unwrap();
    tile::transpose(&ctx, &s2, dout, di, r, c).unwrap();
    let mut want = vec![0f32; r * c];
    tile::transpose_cpu(&mut want, &m, r, c);
    assert_eq!(ctx.download(&s2, dout).unwrap(), want);
    // swizzle is a permutation of each row's 16-byte chunks
    for row in 0..16 {
        let mut seen: Vec<usize> = (0..8).map(|ch| tile::swz_offset(128, row, ch * 16) / 16).collect();
        seen.sort();
        assert_eq!(seen, (row * 8..row * 8 + 8).collect::<Vec<_>>());
    }
    // bench: 256 MiB copy, aligned and word-misaligned, vs cudaMemcpyAsync D2D
    let n = 256usize << 20;
    let (mut bs, mut bd) = (None, None);
    let (a3, s3) = arena_with(&ctx, |a| {
        bs = Some(a.alloc::<u8>("s", n + 64).unwrap());
        bd = Some(a.alloc::<u8>("d", n + 64).unwrap());
    });
    let (ds, dd) = (a3.get(bs.unwrap()), a3.get(bd.unwrap()));
    let ms_ref = time_ms(&ctx, &s3, 10, || ctx.copy(&s3, dd.slice(0, n), ds.slice(0, n)).unwrap());
    let gref = 2.0 * n as f64 / ms_ref / 1e6;
    bench_out("tile", &format!("cudaMemcpyAsync D2D 256MiB: {gref:.0} GB/s (achievable reference) = {:.0}% of {PEAK_GBS}", gref / PEAK_GBS * 100.0));
    for (so, d0, pol) in [(0, 0, Policy::Default), (4, 0, Policy::Default), (4, 0, Policy::Cs), (3, 0, Policy::Default), (0, 0, Policy::EvictFirst)] {
        let ms = time_ms(&ctx, &s3, 10, || tile::copy(&ctx, &s3, dd.slice(d0, n), ds.slice(so, n), pol).unwrap());
        let g = 2.0 * n as f64 / ms / 1e6;
        bench_out("tile", &format!("tile::copy 256MiB src+{so}B {pol:?}: {g:.0} GB/s = {:.0}% of {PEAK_GBS}, {:.0}% of memcpy", g / PEAK_GBS * 100.0, g / gref * 100.0));
    }
    let (r, c) = (8192, 8192);
    let (mut bi, mut bo) = (None, None);
    let (a4, s4) = arena_with(&ctx, |a| {
        bi = Some(a.alloc::<f32>("i", r * c).unwrap());
        bo = Some(a.alloc::<f32>("o", r * c).unwrap());
    });
    let (di, dout) = (a4.get(bi.unwrap()), a4.get(bo.unwrap()));
    let ms = time_ms(&ctx, &s4, 10, || tile::transpose(&ctx, &s4, dout, di, r, c).unwrap());
    let g = 8.0 * (r * c) as f64 / ms / 1e6;
    bench_out("tile", &format!("transpose 8192^2 f32 (swizzled smem): {g:.0} GB/s = {:.0}% of {PEAK_GBS}", g / PEAK_GBS * 100.0));
}

fn gae_like(t: usize, b: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let x = randv(t * b, 11);
    let done = randv(t * b, 12);
    // a = gamma*lambda*(1-done), done ~ 2%
    let a: Vec<f32> = done.iter().map(|&d| if d > 0.96 { 0.0 } else { 0.99 * 0.95 }).collect();
    let init = randv(b, 13);
    (x, a, init)
}

#[test]
fn gae_scan_matches_cpu_cpu_mode() {
    let ctx = cpu();
    let (t, b) = (64, 33);
    let (x, a, init) = gae_like(t, b);
    let (mut bx, mut ba, mut bi, mut by) = (None, None, None, None);
    let (ar, s) = arena_with(&ctx, |m| {
        bx = Some(m.alloc::<f32>("x", t * b).unwrap());
        ba = Some(m.alloc::<f32>("a", t * b).unwrap());
        bi = Some(m.alloc::<f32>("i", b).unwrap());
        by = Some(m.alloc::<f32>("y", t * b).unwrap());
    });
    let (dx, da, di, dy) = (ar.get(bx.unwrap()), ar.get(ba.unwrap()), ar.get(bi.unwrap()), ar.get(by.unwrap()));
    ctx.upload(&s, dx, &x).unwrap();
    ctx.upload(&s, da, &a).unwrap();
    ctx.upload(&s, di, &init).unwrap();
    scan::scan_discounted(&ctx, &s, dx, da, di, dy, t, b, ScanPath::Auto).unwrap();
    // hand check one env
    let e = 5;
    let mut c = init[e];
    for tt in (0..t).rev() {
        c = x[tt * b + e] + a[tt * b + e] * c;
    }
    assert_eq!(ctx.download(&s, dy).unwrap()[e], c);
}

#[test]
#[ignore = "gpu"]
fn gae_scan_matches_cpu() {
    let Some(ctx) = gpu() else { return };
    for &(t, b) in &[(1usize, 1usize), (128, 4096), (257, 3), (2048, 8), (5000, 1), (77, 1000)] {
        let (x, a, init) = gae_like(t, b);
        let (mut bx, mut ba, mut bi, mut by) = (None, None, None, None);
        let (ar, s) = arena_with(&ctx, |m| {
            bx = Some(m.alloc::<f32>("x", t * b).unwrap());
            ba = Some(m.alloc::<f32>("a", t * b).unwrap());
            bi = Some(m.alloc::<f32>("i", b).unwrap());
            by = Some(m.alloc::<f32>("y", t * b).unwrap());
        });
        let (dx, da, di, dy) = (ar.get(bx.unwrap()), ar.get(ba.unwrap()), ar.get(bi.unwrap()), ar.get(by.unwrap()));
        ctx.upload(&s, dx, &x).unwrap();
        ctx.upload(&s, da, &a).unwrap();
        ctx.upload(&s, di, &init).unwrap();
        let mut want = vec![0f32; t * b];
        scan::scan_discounted_cpu(&x, &a, Some(&init), &mut want, t, b);
        scan::scan_discounted(&ctx, &s, dx, da, di, dy, t, b, ScanPath::Sequential).unwrap();
        assert_eq!(ctx.download(&s, dy).unwrap(), want, "sequential bitwise T={t} B={b}");
        scan::scan_discounted(&ctx, &s, dx, da, di, dy, t, b, ScanPath::Chunked).unwrap();
        let got = ctx.download(&s, dy).unwrap();
        let worst = got.iter().zip(&want).map(|(g, w)| (g - w).abs() / (1.0 + w.abs())).fold(0f32, f32::max);
        assert!(worst < 1e-5, "chunked T={t} B={b} rel err {worst}");
    }
    // bench: rollout-shaped (T=128, B=16384) and long-horizon few-env (T=65536, B=16)
    for &(t, b) in &[(128usize, 16384usize), (65536, 16)] {
        let (mut bx, mut ba, mut by) = (None, None, None);
        let (ar, s) = arena_with(&ctx, |m| {
            bx = Some(m.alloc::<f32>("x", t * b).unwrap());
            ba = Some(m.alloc::<f32>("a", t * b).unwrap());
            by = Some(m.alloc::<f32>("y", t * b).unwrap());
        });
        let (dx, da, dy) = (ar.get(bx.unwrap()), ar.get(ba.unwrap()), ar.get(by.unwrap()));
        ctx.memset(&s, dx, 0).unwrap();
        ctx.memset(&s, da, 0).unwrap();
        for p in [ScanPath::Sequential, ScanPath::Chunked] {
            let ms = time_ms(&ctx, &s, 10, || scan::scan_discounted(&ctx, &s, dx, da, Dev::null(), dy, t, b, p).unwrap());
            let g = 12.0 * (t * b) as f64 / ms / 1e6;
            bench_out("scan", &format!("T={t} B={b} {p:?}: {ms:.3} ms, {g:.0} GB/s = {:.0}% of {PEAK_GBS} (auto picks {:?})", g / PEAK_GBS * 100.0, scan::pick_path(&ctx, t, b)));
        }
    }
}

#[test]
#[ignore = "gpu"]
fn compact_matches_cpu_and_append_is_a_permutation() {
    use fta_core::scan::compact;
    let Some(ctx) = gpu() else { return };
    for &(n, p) in &[(1usize, 1.0f32), (5000, 0.3), (1_000_003, 0.02), (300_000, 0.9), (16_777_216, 0.02)] {
        let flags: Vec<u8> = randv(n, n as u64).iter().map(|&r| ((r + 1.0) * 0.5 < p) as u8).collect();
        let (mut bf, mut bo, mut bc, mut bw) = (None, None, None, None);
        let (a, s) = arena_with(&ctx, |a| {
            bf = Some(a.alloc::<u8>("f", n).unwrap());
            bo = Some(a.alloc::<u32>("o", n).unwrap());
            bc = Some(a.alloc::<u32>("c", 1).unwrap());
            bw = Some(a.alloc::<u32>("w", compact::workspace_len(n)).unwrap());
        });
        let (f, o, c, w) = (a.get(bf.unwrap()), a.get(bo.unwrap()), a.get(bc.unwrap()), a.get(bw.unwrap()));
        ctx.upload(&s, f, &flags).unwrap();
        let want = compact::compact_cpu(&flags);
        compact::compact(&ctx, &s, f, o, c, w).unwrap();
        let k = ctx.download(&s, c).unwrap()[0] as usize;
        assert_eq!(k, want.len());
        assert_eq!(ctx.download(&s, o.slice(0, k)).unwrap(), want, "n={n}");
        compact::append(&ctx, &s, f, o, c).unwrap();
        let mut got = ctx.download(&s, o.slice(0, k)).unwrap();
        got.sort();
        assert_eq!(got, want);
        if n == 16_777_216 {
            let ms = time_ms(&ctx, &s, 20, || compact::compact(&ctx, &s, f, o, c, w).unwrap());
            let ma = time_ms(&ctx, &s, 20, || compact::append(&ctx, &s, f, o, c).unwrap());
            bench_out("compact", &format!("16M u8 flags, 2% set: deterministic count->scan->write {:.1} us ({:.0} GB/s flags+idx = {:.0}% of {PEAK_GBS}); warp-aggregated append {:.1} us (one counter, contention-bound)", ms * 1e3, (16_777_216.0 * 2.08) / ms / 1e6, (16_777_216.0 * 2.08) / ms / 1e6 / PEAK_GBS * 100.0, ma * 1e3));
        }
    }
}

#[test]
#[ignore = "gpu"]
fn smallmat_solves_match_cpu() {
    use fta_core::tile::smallmat::{self, Method};
    let Some(ctx) = gpu() else { return };
    let batch = 4096;
    for n in [3usize, 6] {
        // SPD: M M^T + n I
        let r = randv(batch * n * n, 21);
        let mut a = vec![0f32; batch * n * n];
        for b in 0..batch {
            for i in 0..n {
                for j in 0..n {
                    let mut s = if i == j { n as f32 } else { 0.0 };
                    for k in 0..n {
                        s += r[b * n * n + i * n + k] * r[b * n * n + j * n + k];
                    }
                    a[b * n * n + i * n + j] = s;
                }
            }
        }
        let rhs = randv(batch * n, 22);
        let (mut ba, mut br, mut bx) = (None, None, None);
        let (ar, s) = arena_with(&ctx, |m| {
            ba = Some(m.alloc::<f32>("a", batch * n * n).unwrap());
            br = Some(m.alloc::<f32>("r", batch * n).unwrap());
            bx = Some(m.alloc::<f32>("x", batch * n).unwrap());
        });
        let (da, dr, dx) = (ar.get(ba.unwrap()), ar.get(br.unwrap()), ar.get(bx.unwrap()));
        ctx.upload(&s, da, &a).unwrap();
        ctx.upload(&s, dr, &rhs).unwrap();
        for m in [Method::Cholesky, Method::Lu] {
            smallmat::solve(&ctx, &s, n, da, dr, dx, batch, m).unwrap();
            let x = ctx.download(&s, dx).unwrap();
            for b in 0..batch {
                let want = smallmat::solve_cpu(n, &a[b * n * n..(b + 1) * n * n], &rhs[b * n..(b + 1) * n]);
                for i in 0..n {
                    let e = (x[b * n + i] as f64 - want[i]).abs() / (1.0 + want[i].abs());
                    assert!(e < 1e-4, "{m:?} n={n} b={b} i={i}: {} vs {}", x[b * n + i], want[i]);
                }
            }
        }
        // general (non-symmetric) matrix through LU with pivoting: permute rows so pivoting matters
        let mut g = a.clone();
        for b in 0..batch {
            for j in 0..n {
                g.swap(b * n * n + j, b * n * n + (n - 1) * n + j);
            }
            g[b * n * n] = 0.0; // zero leading pivot forces a swap
        }
        ctx.upload(&s, da, &g).unwrap();
        smallmat::solve(&ctx, &s, n, da, dr, dx, batch, Method::Lu).unwrap();
        let x = ctx.download(&s, dx).unwrap();
        for b in (0..batch).step_by(97) {
            let want = smallmat::solve_cpu(n, &g[b * n * n..(b + 1) * n * n], &rhs[b * n..(b + 1) * n]);
            for i in 0..n {
                assert!((x[b * n + i] as f64 - want[i]).abs() / (1.0 + want[i].abs()) < 1e-3, "pivoted LU n={n} b={b}");
            }
        }
    }
    let n = 1000;
    let q = randv(4 * n, 31);
    let v = randv(3 * n, 32);
    let (mut bq, mut bv, mut bo) = (None, None, None);
    let (ar, s) = arena_with(&ctx, |m| {
        bq = Some(m.alloc::<f32>("q", 4 * n).unwrap());
        bv = Some(m.alloc::<f32>("v", 3 * n).unwrap());
        bo = Some(m.alloc::<f32>("o", 3 * n).unwrap());
    });
    let (dq, dv, dout) = (ar.get(bq.unwrap()), ar.get(bv.unwrap()), ar.get(bo.unwrap()));
    ctx.upload(&s, dq, &q).unwrap();
    ctx.upload(&s, dv, &v).unwrap();
    smallmat::qrotate(&ctx, &s, dq, dv, dout, n).unwrap();
    let o = ctx.download(&s, dout).unwrap();
    for i in 0..n {
        let w = smallmat::qrotate_cpu([q[4 * i], q[4 * i + 1], q[4 * i + 2], q[4 * i + 3]], [v[3 * i], v[3 * i + 1], v[3 * i + 2]]);
        for k in 0..3 {
            assert!((o[3 * i + k] - w[k]).abs() < 1e-5, "qrotate {i}");
        }
    }
    // bench: 1M 6x6 SPD solves
    let batch = 1 << 20;
    let (mut ba, mut br, mut bx) = (None, None, None);
    let (ar, s) = arena_with(&ctx, |m| {
        ba = Some(m.alloc::<f32>("a", batch * 36).unwrap());
        br = Some(m.alloc::<f32>("r", batch * 6).unwrap());
        bx = Some(m.alloc::<f32>("x", batch * 6).unwrap());
    });
    let (da, dr, dx) = (ar.get(ba.unwrap()), ar.get(br.unwrap()), ar.get(bx.unwrap()));
    ctx.fill_u32(&s, da, 1.0f32.to_bits()).unwrap();
    for m in [Method::Cholesky, Method::Lu] {
        let ms = time_ms(&ctx, &s, 10, || smallmat::solve(&ctx, &s, 6, da, dr, dx, batch, m).unwrap());
        let g = (batch * 48 * 4) as f64 / ms / 1e6;
        bench_out("smallmat", &format!("1M batched 6x6 {m:?} solves (1 thread/system): {ms:.3} ms, {:.0} Msolves/s, {g:.0} GB/s = {:.0}% of {PEAK_GBS}", batch as f64 / ms / 1e3, g / PEAK_GBS * 100.0));
    }
}
