//! GPU end-to-end for graphs, op linking, kernel regions, memory/OOM, comm overlap, zones,
//! clock alignment, change points and the multi-rank merge, on `fixtures/prof_features.cu`.
//! Runs only with FTA_GPU_TESTS=1 (needs an idle CUDA GPU + nvcc + Visual Studio on Windows):
//!   FTA_GPU_TESTS=1 cargo test -p fta-prof --test features_gpu -- --nocapture --test-threads=1
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

fn on() -> bool { let ok = std::env::var("FTA_GPU_TESTS").as_deref() == Ok("1"); if !ok { eprintln!("FTA_GPU_TESTS!=1, skipping"); } ok }
fn tmp() -> PathBuf { PathBuf::from(env!("CARGO_TARGET_TMPDIR")) }
fn target_dir() -> PathBuf { tmp().parent().unwrap().to_path_buf() }

fn fixture() -> PathBuf {
    let src = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/prof_features.cu");
    let hdr = concat!(env!("CARGO_MANIFEST_DIR"), "/../fta-instr/include/fta_region.cuh");
    let exe = tmp().join(if cfg!(windows) { "prof_features.exe" } else { "prof_features" });
    let mt = |p: &str| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    if std::fs::metadata(&exe).and_then(|m| m.modified()).ok().is_some_and(|t| Some(t) >= mt(src) && Some(t) >= mt(hdr)) { return exe; }
    let nvcc = format!("nvcc -O2 -arch=sm_120 -Xcompiler /wd4819 -o \"{}\" \"{}\"", exe.display(), src);
    let vs = Command::new(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe").args(["-latest", "-products", "*", "-property", "installationPath"]).output().unwrap();
    let vs = String::from_utf8_lossy(&vs.stdout).trim().to_string();
    let bat = tmp().join("build_prof_features.bat");
    std::fs::write(&bat, format!("@call \"{vs}\\VC\\Auxiliary\\Build\\vcvars64.bat\" >nul\r\n{nvcc}\r\n")).unwrap();
    let o = Command::new("cmd").arg("/c").arg(&bat).output().unwrap();
    assert!(o.status.success() && exe.exists(), "nvcc: {}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    exe
}

/// fta_gpu_trace.dll (injection) and fta_instr.dll (zones) next to the fta-prof binary.
fn libs() -> PathBuf {
    let st = Command::new(env!("CARGO")).args(["build", "-q", "-p", "fta-gpu-trace", "-p", "fta-instr"]).status().unwrap();
    assert!(st.success());
    target_dir().join("debug").join(if cfg!(windows) { "fta_instr.dll" } else { "libfta_instr.so" })
}

fn run(name: &str, args: &[&str], env: &[(&str, &str)]) -> (Value, PathBuf) {
    let out = tmp().join(format!("feat_{name}"));
    let _ = std::fs::remove_dir_all(&out);
    let mut c = Command::new(env!("CARGO_BIN_EXE_fta-prof"));
    c.args(["--json", "run", "--budget", "40", "--out"]).arg(&out).arg("--").arg(fixture()).args(args).env("FTA_INSTR_LIB", libs());
    for (k, v) in env { c.env(k, v); }
    let t = Instant::now();
    let o = c.output().unwrap();
    let v: Value = serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("{e}: {}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)));
    eprintln!("[{name}] {:.1}s collectors {}", t.elapsed().as_secs_f64(), v["measurement"]["collectors"]);
    (v, out)
}

fn ids(v: &Value) -> Vec<String> { v["findings"].as_array().unwrap().iter().map(|f| f["id"].as_str().unwrap().to_string()).collect() }
fn analysis(out: &Path) -> Value { serde_json::from_slice(&std::fs::read(out.join("analysis.json")).unwrap()).unwrap() }

#[test]
fn graph_ops_regions_oom_zones_comm() {
    if !on() { return; }
    let (v, out) = run("graph", &["2000", "graph", "ops", "comm", "regions", "oom", "zones", "extra=50"], &[]);
    let _a = analysis(&out);
    let f = ids(&v);
    eprintln!("findings {f:?}");
    // CUDA graph: one captured graph (1 work + 30 tiny kernel nodes), every step launches the same exec
    let g = &v["graphs"];
    eprintln!("graphs {g}");
    assert!(g["captured"].as_u64() >= Some(1) && g["launches"].as_u64() >= Some(1500), "{g}");
    assert!((g["avg_kernels_per_launch"].as_f64().unwrap() - 31.0).abs() < 0.5, "{g}");
    assert!(!f.contains(&"cuda-graph-candidate".to_string()) && !f.contains(&"graph-reinstantiate".to_string()), "{f:?}");
    // ops <-> kernels with Python stack + shapes
    let ops = v["ops"].as_array().unwrap();
    eprintln!("ops {}", serde_json::to_string(ops).unwrap());
    let lin = ops.iter().find(|o| o["name"] == "aten::linear").expect("aten::linear op");
    assert_eq!(lin["at"], "forward (model.py:42)");
    assert_eq!(lin["shapes"], "float32[4096, 1024]");
    assert!(lin["calls"].as_u64() >= Some(1500) && lin["top_kernel"].as_str().unwrap().starts_with("work"), "{lin}");
    let ar = ops.iter().find(|o| o["name"] == "c10d::allreduce_").expect("allreduce op");
    assert!(ar["top_kernel"].as_str().unwrap().starts_with("ncclDevKernel"), "{ar}");
    // memory: OOM snapshot with the live segments at the time
    let m = &v["memory"];
    eprintln!("memory {m}");
    assert!(m["failed"].as_u64() >= Some(1) && m["peak_live_bytes"].as_u64() >= Some(8 << 20), "{m}");
    assert!(f.contains(&"gpu-oom".to_string()), "{f:?}");
    // live at OOM: two 4 MiB fixture buffers + the 32 MiB region buffer
    let snap = m["snapshots"].as_array().unwrap();
    assert!(snap.iter().any(|s| s.as_str().unwrap() == "oom: 40.0 MiB live in 3 segments, request 1048576.0 MiB"), "{snap:?}");
    // comm: the stand-in all-reduce is partly hidden behind compute
    let b = &v["breakdown_pct"];
    eprintln!("breakdown {b}");
    assert!(b["comm_pct"].as_f64() > Some(1.0) && b["comm_overlapped_pct"].as_f64() > Some(0.1), "{b}");
    // kernel regions: inside their kernel, attributed to `work`, both phases present
    let rg = v["regions"].as_array().unwrap();
    eprintln!("regions {}", serde_json::to_string(rg).unwrap());
    for name in ["phase_a", "phase_b"] {
        let r = rg.iter().find(|r| r["region"] == name).unwrap_or_else(|| panic!("{name}"));
        assert!(r["kernel"].as_str().unwrap().starts_with("work"), "{r}");
        assert!(r["inside_kernel_pct"].as_f64() >= Some(99.0), "{r}");
        assert!(r["mean_us"].as_f64() > Some(0.2), "{r}");
    }
    // clocks: GPU globaltimer <-> host within a few us, TSC fit
    let clock = &v["clock"];
    eprintln!("clock {clock}");
    assert!(clock["gpu_pairs"].as_u64() >= Some(2) && clock["gpu_uncert_ns"].as_f64().is_some_and(|u| u < 5_000.0), "{clock}");
    assert!(clock["cupti_minus_host_ns"].as_f64().is_some_and(|d| d.abs() < 1e6), "CUPTI and host clocks should agree: {clock}");
    assert!(clock["tsc_mhz"].as_f64() > Some(500.0) && clock["tsc_resid_ns"].as_f64() < Some(1_000.0), "{clock}");
    // zones: nested host zones with self time
    let z = v["zones"].as_array().unwrap();
    eprintln!("zones {}", serde_json::to_string(z).unwrap());
    let step = z.iter().find(|z| z["name"] == "host_step").unwrap();
    let prep = z.iter().find(|z| z["name"] == "prepare_batch").unwrap();
    assert!(step["calls"].as_u64() >= Some(1500) && step["calls"] == prep["calls"]);
    assert!(prep["total_us"].as_f64().unwrap() / prep["calls"].as_f64().unwrap() >= 50.0);
    assert!(step["self_us"].as_f64() < step["total_us"].as_f64());
}

#[test]
fn eager_tiny_kernels_suggest_graphs_and_recapture_is_flagged() {
    if !on() { return; }
    let (v, _) = run("eager", &["1500", "eager", "allocstep"], &[]);
    let f = ids(&v);
    eprintln!("eager findings {f:?} graphs {}", v["graphs"]);
    assert!(f.contains(&"cuda-graph-candidate".to_string()), "{f:?}");
    assert!(f.contains(&"alloc-in-step".to_string()), "{f:?}");
    let (v, _) = run("recapture", &["800", "recapture"], &[]);
    let f = ids(&v);
    eprintln!("recapture findings {f:?} graphs {}", v["graphs"]);
    assert!(f.contains(&"graph-reinstantiate".to_string()), "{f:?}");
    assert!(v["graphs"]["graphs"].as_u64() >= Some(400), "{}", v["graphs"]);
}

#[test]
fn ranks_merge_names_the_slow_rank() {
    if !on() { return; }
    let mut dirs = vec![];
    for r in 0..3u32 {
        let extra = if r == 2 { "extra=1500" } else { "extra=300" };
        let (v, out) = run(&format!("rank{r}"), &["1500", "graph", extra], &[("RANK", &r.to_string()), ("WORLD_SIZE", "3")]);
        assert_eq!(v["rank"], r);
        dirs.push(out);
    }
    let o = Command::new(env!("CARGO_BIN_EXE_fta-prof")).arg("--json").arg("merge").args(&dirs).output().unwrap();
    let v: Value = serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&o.stderr)));
    eprintln!("merge {}", serde_json::to_string_pretty(&v).unwrap());
    let f = &v["findings"][0];
    assert_eq!(f["id"], "straggler-rank");
    assert!(f["where_"].as_str().unwrap().starts_with("rank 2"), "{f}");
}
