//! GPU accuracy test: profile tests/fixtures/tiny.cu with our injection library and with
//! Nsight Systems, compare per-kernel median durations (±3 %).
//! Runs only with FTA_GPU_TESTS=1 (the GPU may be in use by training jobs otherwise).
use fta_prof_model::{GpuEventKind, Session};
use std::path::{Path, PathBuf};
use std::process::Command;

fn gated() -> bool {
    if std::env::var("FTA_GPU_TESTS").as_deref() != Ok("1") { eprintln!("skipped: set FTA_GPU_TESTS=1"); return false; }
    true
}

fn work_dir() -> PathBuf {
    let d = std::env::temp_dir().join(format!("fta-gpu-trace-test-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn build_fixture(dir: &Path) -> PathBuf {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny.cu");
    let exe = dir.join(if cfg!(windows) { "tiny.exe" } else { "tiny" });
    let nvcc_args = format!("nvcc -O2 -arch=native -o \"{}\" \"{}\"", exe.display(), src.display());
    let st = if cfg!(windows) && Command::new("cl").arg("/?").output().is_err() {
        // locate vcvars64.bat via vswhere so nvcc finds cl.exe
        let vswhere = r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe";
        let out = Command::new(vswhere).args(["-latest", "-products", "*", "-property", "installationPath"]).output().expect("vswhere");
        let vs = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let bat = dir.join("build.bat");
        std::fs::write(&bat, format!("@call \"{vs}\\VC\\Auxiliary\\Build\\vcvars64.bat\" >nul\r\n{nvcc_args}\r\n")).unwrap();
        Command::new("cmd").arg("/c").arg(&bat).status().unwrap()
    } else if cfg!(windows) {
        Command::new("cmd").args(["/c", &nvcc_args]).status().unwrap()
    } else {
        Command::new("sh").args(["-c", &nvcc_args]).status().unwrap()
    };
    assert!(st.success() && exe.exists(), "nvcc failed");
    exe
}

fn injection_lib() -> PathBuf {
    let deps = std::env::current_exe().unwrap().parent().unwrap().to_path_buf();
    let name = if cfg!(windows) { "fta_gpu_trace.dll" } else { "libfta_gpu_trace.so" };
    [deps.join(name), deps.parent().unwrap().join(name)].into_iter().find(|p| p.exists()).expect("cdylib not built")
}

fn nsys() -> PathBuf {
    if let Ok(p) = std::env::var("NSYS") { return p.into(); }
    if cfg!(windows) {
        let base = Path::new(r"C:\Program Files\NVIDIA Corporation");
        for e in std::fs::read_dir(base).unwrap().flatten() {
            let p = e.path().join("target-windows-x64/nsys.exe");
            if e.file_name().to_string_lossy().starts_with("Nsight Systems") && p.exists() { return p; }
        }
    }
    "nsys".into()
}

fn median(v: &mut [u64]) -> f64 { v.sort_unstable(); let n = v.len(); if n % 2 == 1 { v[n / 2] as f64 } else { (v[n / 2 - 1] + v[n / 2]) as f64 / 2.0 } }

/// Normalize "busy(float*, int, int)" / "busy(float *, int, int)" → "busy"
fn short(n: &str) -> String { n.split('(').next().unwrap().trim().to_string() }

#[test]
fn kernel_durations_match_nsys() {
    if !gated() { return; }
    let dir = work_dir();
    let exe = build_fixture(&dir);
    // --- ours
    let trace = dir.join("trace.bin");
    let t = std::time::Instant::now();
    let st = Command::new(&exe).env("CUDA_INJECTION64_PATH", injection_lib()).env("FTA_TRACE_OUT", &trace).status().unwrap();
    let ours_wall = t.elapsed();
    assert!(st.success());
    let mut s = Session::default();
    fta_gpu_trace::collect(&fta_gpu_trace::Cfg { trace_file: Some(trace), ..Default::default() }, &mut s).unwrap();
    let mut ours: std::collections::BTreeMap<String, Vec<u64>> = Default::default();
    for e in &s.gpu { if let GpuEventKind::Kernel { name, .. } = &e.kind { ours.entry(short(name)).or_default().push(e.dur_ns()); } }
    // --- nsys
    let rep = dir.join("nsys");
    let t = std::time::Instant::now();
    let st = Command::new(nsys()).args(["profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none", "--force-overwrite=true", "-o"]).arg(&rep).arg(&exe).status().unwrap();
    let nsys_wall = t.elapsed();
    assert!(st.success());
    let out = Command::new(nsys()).args(["stats", "--report", "cuda_gpu_kern_sum", "--format", "csv", "--force-export=true"]).arg(rep.with_extension("nsys-rep")).output().unwrap();
    let csv = String::from_utf8_lossy(&out.stdout);
    let mut checked = 0;
    eprintln!("wall: ours {ours_wall:?}, nsys {nsys_wall:?}; overhead_pct={:?}", s.meta.overhead_pct);
    for line in csv.lines().skip_while(|l| !l.starts_with("Time")).skip(1) {
        // Time(%),Total,Instances,Avg,Med,Min,Max,StdDev,"Name"
        let cols: Vec<&str> = line.splitn(9, ',').collect();
        if cols.len() < 9 { continue; }
        let (inst, med): (usize, f64) = (cols[2].parse().unwrap(), cols[4].parse().unwrap());
        let name = short(cols[8].trim_matches('"'));
        let keys = format!("{:?}", ours.keys().collect::<Vec<_>>());
        let v = ours.get_mut(&name).unwrap_or_else(|| panic!("kernel {name} missing in our trace: {keys}"));
        assert_eq!(v.len(), inst, "{name} instance count");
        let m = median(v);
        let err = (m - med).abs() / med;
        eprintln!("{name}: ours median {m:.0} ns, nsys median {med:.0} ns, diff {:.2}%", err * 100.0);
        assert!(err <= 0.03, "{name}: {:.2}% > 3%", err * 100.0);
        checked += 1;
    }
    assert_eq!(checked, 3, "nsys csv:\n{csv}");
    let _ = std::fs::remove_dir_all(dir);
}

/// Dormant injection switched on for a short window via the control file while the target runs.
#[test]
fn dormant_then_on_demand_window() {
    if !gated() { return; }
    let dir = work_dir();
    let exe = build_fixture(&dir);
    let trace = dir.join("trace.bin");
    let ctl = dir.join("ctl");
    let mut child = Command::new(&exe).arg("3").env("CUDA_INJECTION64_PATH", injection_lib()).env("FTA_TRACE_OUT", &trace)
        .env("FTA_TRACE_CTL", &ctl).env("FTA_TRACE_MODE", "dormant").spawn().unwrap();
    std::thread::sleep(std::time::Duration::from_millis(1500));
    // streaming: nothing but header/device records yet
    let mut tail = fta_gpu_trace::format::Tail::open(&trace).unwrap();
    tail.poll().unwrap();
    let kernels_before = tail.dec.out.recs.iter().filter(|r| r.kind == fta_gpu_trace::format::kind::KERNEL).count();
    fta_gpu_trace::control::send(&ctl, "on 0.5").unwrap();
    std::thread::sleep(std::time::Duration::from_millis(1200));
    tail.poll().unwrap(); // live read while the target is still running
    let live = tail.dec.out.recs.iter().filter(|r| r.kind == fta_gpu_trace::format::kind::KERNEL).count();
    assert!(child.wait().unwrap().success());
    tail.poll().unwrap();
    let d = &tail.dec.out;
    let all = d.recs.iter().filter(|r| r.kind == fta_gpu_trace::format::kind::KERNEL).count();
    let k: Vec<_> = d.recs.iter().filter(|r| r.kind == fta_gpu_trace::format::kind::KERNEL && r.start != 0).collect();
    // kernels still in flight at the on/off switch may lack timestamps
    assert!(all - k.len() <= 4, "too many kernels without timestamps: {}", all - k.len());
    eprintln!("kernels: before-on {kernels_before}, live {live}, total {}, states {:?}", k.len(), d.states);
    assert_eq!(kernels_before, 0);
    assert!(live > 0, "streamed records not visible while running");
    assert_eq!(d.states.len(), 2, "one on/off window");
    let (on, off) = (d.states[0].ts, d.states[1].ts);
    let win = (off - on) as f64 / 1e9;
    assert!((0.4..1.0).contains(&win), "window {win}s");
    // work already in flight at "on" / launched just before "off" overlaps the window edges
    assert!(k.iter().all(|r| r.end >= on && r.start <= off + 20_000_000 && r.start + 20_000_000 >= on), "kernels outside window: {:?}", k.iter().filter(|r| !(r.end >= on && r.start <= off + 20_000_000 && r.start + 20_000_000 >= on)).map(|r| (r.start as i64 - on as i64, r.end as i64 - on as i64, r.corr)).take(5).collect::<Vec<_>>());
    assert!(k.iter().all(|r| d.str(r.name).contains("vecAdd")));
    let _ = std::fs::remove_dir_all(dir);
}
