//! GPU tests. Run only with FTA_GPU_TESTS=1:
//!   FTA_GPU_TESTS=1 cargo test -p fta-gpu-metrics --test gpu -- --nocapture --test-threads=1
//! Counter-based tests need GPU performance-counter permission (admin, or on Windows the NVIDIA App
//! "Manage GPU Performance Counters" = all users; on Linux `NVreg_RestrictProfilingToAdminUsers=0`).
//! Whether permission exists is decided once by asking `ncu` (the reference tool). Only when ncu is
//! also denied do counter tests print SKIP; if ncu has access, any permission error or wrong value of
//! ours FAILS the test.

use std::collections::BTreeMap;
use std::process::Command;
use std::sync::OnceLock;

fn gpu() -> bool { std::env::var("FTA_GPU_TESTS").map(|v| v == "1").unwrap_or(false) }

const PERM: [&str; 2] = ["INSUFFICIENT_PRIVILEGES", "ERR_NVGPUCTRPERM"];
fn denied(t: &str) -> bool { PERM.iter().any(|p| t.contains(p)) }

fn fixture() -> std::path::PathBuf {
    static P: OnceLock<std::path::PathBuf> = OnceLock::new();
    P.get_or_init(|| {
        let st = Command::new(env!("CARGO")).args(["build", "-q", "-p", "fta-gpu-metrics", "--example", "fixture"]).status().unwrap();
        assert!(st.success());
        let mut p = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).parent().unwrap().join("debug/examples/fixture");
        if cfg!(windows) { p.set_extension("exe"); }
        p
    }).clone()
}

fn ncu() -> &'static str { if cfg!(windows) { "ncu.bat" } else { "ncu" } }

fn out_text(o: &std::process::Output) -> String { format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)) }

/// Some(true) = counters accessible (ncu profiled a kernel), Some(false) = ERR_NVGPUCTRPERM, None = no ncu.
fn counters_allowed() -> Option<bool> {
    static A: OnceLock<Option<bool>> = OnceLock::new();
    *A.get_or_init(|| {
        let o = Command::new(ncu()).args(["--csv", "--metrics", "gpu__time_duration.sum"]).arg(fixture()).output().ok()?;
        let t = out_text(&o);
        if denied(&t) { return Some(false); }
        Some(t.contains("gpu__time_duration.sum"))
    })
}

/// Fixture output: `key=value` lines -> map.
fn kv(t: &str) -> BTreeMap<String, f64> {
    t.lines().filter_map(|l| l.split_once('=')).filter_map(|(k, v)| Some((k.trim().to_string(), v.split_whitespace().next()?.parse().ok()?))).collect()
}

#[test]
fn probe_measures_peaks() {
    if !gpu() { eprintln!("FTA_GPU_TESTS!=1; skipping"); return; }
    let d = fta_gpu_metrics::sol::probe::measure("NVIDIA GeForce RTX 5070 Ti").unwrap();
    let spec = fta_gpu_metrics::peak_for("RTX 5070 Ti").unwrap();
    eprintln!("measured: dram {:.0} GB/s ({:.0}% of spec), fp32 {:.2} TFLOP/s ({:.0}% of spec)",
        d.dram_bw / 1e9, 100.0 * d.dram_bw / spec.dram_bw, d.fp32_flops / 1e12, 100.0 * d.fp32_flops / spec.fp32_flops);
    assert!(d.dram_bw > 0.4 * spec.dram_bw && d.dram_bw < 1.1 * spec.dram_bw);
    assert!(d.fp32_flops > 0.4 * spec.fp32_flops && d.fp32_flops < 1.15 * spec.fp32_flops);
}

/// Compare 5 key metrics of the fixture kernel with `ncu --csv` within ±5 %. Both sides flush caches
/// between replay passes and run at the GPU's own clocks (`--clock-control none`).
/// Single runs are noisy on both sides (ncu itself gave 155.5/146.0/145.5 us and 50.3/44.2/44.1 MB of
/// DRAM writes for three identical runs: the copy's last writes may or may not leave L2 before the
/// range ends), so each side is the median of `RUNS` runs.
#[test]
fn range_profiler_matches_ncu() {
    if !gpu() { eprintln!("FTA_GPU_TESTS!=1; skipping"); return; }
    const M: [&str; 5] = [
        "gpu__time_duration.sum", "dram__bytes_op_read.sum", "dram__bytes_op_write.sum",
        "smsp__inst_executed.sum", "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    ];
    const RUNS: usize = 5;
    let allowed = counters_allowed();
    let fx = fixture();
    let mut ours_runs = Vec::new();
    for _ in 0..RUNS {
        let ours = Command::new(&fx).arg("--self").arg(M.join(",")).output().unwrap();
        let ours_txt = out_text(&ours);
        match (allowed, denied(&ours_txt)) {
            (Some(false), _) => { eprintln!("SKIP(ERR_NVGPUCTRPERM: ncu is denied too): {ours_txt}"); return; }
            (None, true) => { eprintln!("SKIP(no ncu, ours denied): {ours_txt}"); return; }
            (Some(true), true) => panic!("ncu can read counters but our range profiler is denied:\n{ours_txt}"),
            _ => {}
        }
        assert!(ours.status.success(), "{ours_txt}");
        assert_eq!(ours_txt.matches("range=").count(), 1, "expected exactly one profiled range:\n{ours_txt}");
        ours_runs.push(kv(&ours_txt));
    }
    let mut ncu_runs = Vec::new();
    for _ in 0..RUNS {
        let out = Command::new(ncu()).args(["--csv", "--cache-control", "all", "--clock-control", "none", "--metrics", &M.join(","), fx.to_str().unwrap()]).output().expect("ncu");
        let txt = out_text(&out);
        assert!(!denied(&txt), "ncu denied after the permission probe passed:\n{txt}");
        let rows = fta_gpu_metrics::ncu::parse(&txt);
        let (_, theirs) = rows.into_iter().find(|(k, _)| k.contains("fta_copy")).unwrap_or_else(|| panic!("fta_copy row in ncu output:\n{txt}"));
        ncu_runs.push(theirs);
    }
    let median = |runs: &[BTreeMap<String, f64>], m: &str| -> (f64, Vec<f64>) {
        let mut v: Vec<f64> = runs.iter().map(|r| *r.get(m).unwrap_or_else(|| panic!("missing {m}: {r:?}"))).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (v[v.len() / 2], v)
    };
    let mut bad = Vec::new();
    for m in M {
        let ((a, av), (b, bv)) = (median(&ours_runs, m), median(&ncu_runs, m));
        assert!(a > 0.0 && b > 0.0, "{m}: ours={a} ncu={b} (zero means the counter was not collected)");
        let rel = (a - b).abs() / b.abs();
        eprintln!("{m:48} ours={a:>13.0} ncu={b:>13.0} diff={:>5.2}%  ours runs {av:?} ncu runs {bv:?}", rel * 100.0);
        if rel > 0.05 { bad.push(m); }
    }
    assert!(bad.is_empty(), "outside ±5 %: {bad:?}");
}

/// SASS metrics (binary patching, instruction level): per-kernel sums of the per-PC records equal ncu's
/// instruction counters exactly, and every PC of the kernel has a record.
#[test]
fn sass_metrics_match_ncu() {
    if !gpu() { eprintln!("FTA_GPU_TESTS!=1; skipping"); return; }
    let allowed = counters_allowed();
    let fx = fixture();
    let ours = Command::new(&fx).arg("--sass").output().unwrap();
    let txt = out_text(&ours);
    match (allowed, denied(&txt)) {
        (Some(false), _) => { eprintln!("SKIP(ERR_NVGPUCTRPERM: ncu is denied too): {txt}"); return; }
        (None, true) => { eprintln!("SKIP(no ncu, ours denied): {txt}"); return; }
        (Some(true), true) => panic!("ncu can read counters but SASS metrics are denied:\n{txt}"),
        _ => {}
    }
    eprintln!("--sass:\n{txt}");
    assert!(ours.status.success(), "{txt}");
    let get = |k: &str| -> f64 { txt.lines().find_map(|l| l.strip_prefix(&format!("kernel=fta_copy {k}="))).unwrap_or_else(|| panic!("no {k}:\n{txt}")).trim().parse().unwrap() };
    let pcs: usize = txt.lines().find_map(|l| l.strip_prefix("kernel=fta_copy pcs=")).expect("pcs line").trim().parse().unwrap();
    assert!(pcs >= 10, "only {pcs} instruction records");
    let ms = "smsp__inst_executed.sum,smsp__thread_inst_executed.sum";
    let out = Command::new(ncu()).args(["--csv", "--metrics", ms, fx.to_str().unwrap()]).output().expect("ncu");
    let nt = out_text(&out);
    let rows = fta_gpu_metrics::ncu::parse(&nt);
    let (_, theirs) = rows.into_iter().find(|(k, _)| k.contains("fta_copy")).unwrap_or_else(|| panic!("fta_copy row:\n{nt}"));
    for (a, b) in [("smsp__sass_inst_executed", "smsp__inst_executed.sum"), ("smsp__sass_thread_inst_executed", "smsp__thread_inst_executed.sum")] {
        let (x, y) = (get(a), theirs[b]);
        eprintln!("{a} ours={x} ncu {b}={y}");
        assert_eq!(x, y, "{a} vs ncu {b}");
    }
}

#[test]
fn pc_sampling_produces_stalls() {
    if !gpu() { eprintln!("FTA_GPU_TESTS!=1; skipping"); return; }
    let o = Command::new(fixture()).arg("--pc").output().unwrap();
    let t = out_text(&o);
    match (counters_allowed(), denied(&t)) {
        (Some(false), true) | (None, true) => { eprintln!("SKIP --pc (ERR_NVGPUCTRPERM, ncu denied too)"); return; }
        (Some(true), true) => panic!("ncu can read counters but PC sampling is denied:\n{t}"),
        _ => {}
    }
    eprintln!("--pc:\n{t}");
    assert!(o.status.success(), "{t}");
    let total = kv(&t).get("total_samples").copied().unwrap_or(0.0);
    assert!(total > 100.0, "too few PC samples: {total}");
    let line = t.lines().find(|l| l.starts_with("kernel=fta_copy")).expect("fta_copy kernel in PC samples");
    assert!(!line.contains("None"), "{line}");
    // stall histogram lines "  reason=fraction" follow the kernel line and sum to 1
    let fr: f64 = t.lines().skip_while(|l| !l.starts_with("kernel=fta_copy")).skip(1).take_while(|l| l.starts_with("  ")).filter_map(|l| l.trim().split_once('=')?.1.parse::<f64>().ok()).sum();
    assert!((fr - 1.0).abs() < 0.02, "stall fractions sum to {fr}");
}

#[test]
fn pm_sampling_produces_series() {
    if !gpu() { eprintln!("FTA_GPU_TESTS!=1; skipping"); return; }
    let o = Command::new(fixture()).arg("--pm").output().unwrap();
    let t = out_text(&o);
    match (counters_allowed(), denied(&t)) {
        (Some(false), true) | (None, true) => { eprintln!("SKIP --pm (ERR_NVGPUCTRPERM, ncu denied too)"); return; }
        (Some(true), true) => panic!("ncu can read counters but PM sampling is denied:\n{t}"),
        _ => {}
    }
    eprintln!("--pm:\n{t}");
    assert!(o.status.success(), "{t}");
    let n = kv(&t).get("samples").copied().unwrap_or(0.0);
    assert!(n >= 20.0, "too few PM samples: {n}");
    // 200 launches of a 128 MiB copy keep DRAM busy: the peak sample must show real DRAM traffic
    let dram = t.lines().find(|l| l.starts_with("dram__throughput")).expect("dram series");
    let mx: f64 = dram.split("max=").nth(1).and_then(|s| s.split_whitespace().next()).and_then(|s| s.parse().ok()).unwrap();
    assert!(mx > 30.0 && mx <= 100.5, "dram throughput max {mx}%");
}
