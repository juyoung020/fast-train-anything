use std::path::PathBuf;
use std::process::Command;

fn build_fixture() -> Option<PathBuf> {
    let src = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/san_bugs.cu");
    let dir = std::env::temp_dir().join("fta-prof-check-fixture");
    std::fs::create_dir_all(&dir).ok()?;
    let exe = dir.join(if cfg!(windows) { "san_bugs.exe" } else { "san_bugs" });
    let fresh = |p: &PathBuf| std::fs::metadata(p).and_then(|m| m.modified()).ok() >= std::fs::metadata(src).and_then(|m| m.modified()).ok();
    if exe.exists() && fresh(&exe) { return Some(exe); }
    let nvcc = format!("nvcc -O2 -arch=sm_120 -lineinfo -o \"{}\" \"{}\"", exe.display(), src);
    let st = if cfg!(windows) {
        let vs = String::from_utf8(Command::new(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe").args(["-latest", "-property", "installationPath"]).output().ok()?.stdout).ok()?;
        let bat = dir.join("build.bat");
        std::fs::write(&bat, format!("@call \"{}\\VC\\Auxiliary\\Build\\vcvars64.bat\" >nul\r\n{nvcc}\r\n", vs.trim())).ok()?;
        Command::new("cmd").arg("/c").arg(&bat).output().ok()?
    } else { Command::new("sh").arg("-c").arg(&nvcc).output().ok()? };
    if !st.status.success() || !exe.exists() { eprintln!("nvcc failed: {}", String::from_utf8_lossy(&st.stdout)); return None; }
    Some(exe)
}

fn sanitizer_lib() -> PathBuf {
    let ws = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let st = Command::new(cargo).current_dir(ws).args(["build", "--release", "-p", "fta-sanitizer"]).status().expect("cargo");
    assert!(st.success(), "cargo build -p fta-sanitizer failed");
    let target = std::env::var_os("CARGO_TARGET_DIR").map(PathBuf::from).unwrap_or_else(|| ws.join("target"));
    let lib = target.join("release").join(if cfg!(windows) { "fta_sanitizer.dll" } else { "libfta_sanitizer.so" });
    assert!(lib.exists(), "{} missing after build", lib.display());
    lib
}

fn check(exe: &PathBuf, mode: &str, tool: &str) -> serde_json::Value {
    let out = std::env::temp_dir().join(format!("fta-prof-check-{mode}-{}", std::process::id()));
    let o = Command::new(env!("CARGO_BIN_EXE_fta-prof")).env("FTA_SANITIZER_LIB", sanitizer_lib()).args(["--json", "check", "--tool"]).args(tool.split(' ')).arg("--out").arg(&out).arg("--").arg(exe).arg(mode).output().unwrap();
    let v: serde_json::Value = serde_json::from_str(String::from_utf8_lossy(&o.stdout).trim()).unwrap_or_else(|_| panic!("{}", String::from_utf8_lossy(&o.stderr)));
    let _ = std::fs::remove_dir_all(out);
    v
}

#[test]
fn memcheck_initcheck_racecheck_on_fixture() {
    if std::env::var("FTA_GPU_TESTS").as_deref() != Ok("1") { eprintln!("FTA_GPU_TESTS!=1, skipping"); return; }
    let Some(exe) = build_fixture() else { eprintln!("SKIP: cannot build san_bugs.cu"); return };
    for (mode, tool, id, line) in [("oob", "memcheck", "check-oob-global", 5), ("uninit", "initcheck", "check-uninit-read", 6), ("race", "racecheck", "check-race-raw", 12), ("sync", "synccheck", "check-sync-missed", 18)] {
        let v = check(&exe, mode, tool);
        eprintln!("{mode}: {}", v["findings"]);
        let fs = v["findings"].as_array().unwrap_or_else(|| panic!("{mode}: no findings in {v}"));
        assert!(!fs.is_empty() && fs.iter().all(|f| f["id"] == id), "{mode}: {fs:?}");
        assert!(fs.iter().any(|f| f["where_"].as_str().unwrap().ends_with(&format!("san_bugs.cu:{line}"))), "{mode}: {fs:?}");
    }
    let o = Command::new(env!("CARGO_BIN_EXE_fta-prof")).env("FTA_SANITIZER_LIB", "C:/nonexistent/fta_sanitizer.dll").args(["--json", "check", "--"]).arg(&exe).arg("clean").output().unwrap();
    let v: serde_json::Value = serde_json::from_str(String::from_utf8_lossy(&o.stdout).trim()).unwrap();
    assert_eq!(v["verdict"], "fail");
    assert!(v["error"].as_str().unwrap().contains("cargo build --release -p fta-sanitizer"), "{v}");
    let v = check(&exe, "clean", "all");
    assert_eq!(v["verdict"], "clean", "{}", v["findings"]);
    assert_eq!(v["launches_checked"], 7);
    let v = check(&exe, "clean", "nan");
    assert_eq!(v["verdict"], "clean", "{}", v["findings"]);
    assert!(v["nan"].is_null());
    let v = check(&exe, "nan", "nan");
    eprintln!("nan: {}", v["nan"]);
    assert_eq!(v["verdict"], "bottleneck", "{v}");
    assert!(v["nan"]["kernel"].as_str().unwrap().contains("recip"), "{}", v["nan"]);
    assert_eq!(v["nan"]["index"], 37);
    assert_eq!(v["nan"]["value"], "inf");
    assert_eq!(v["nan"]["source"], "written-range");
    assert_eq!(v["findings"][0]["id"], "check-nan-origin");
    let v = check(&exe, "nan", "nan --nan-scan-all");
    assert!(v["nan"]["kernel"].as_str().unwrap().contains("recip"), "{}", v["nan"]);
    let v = check(&exe, "race", "racecheck,memcheck");
    assert!(v["errors"].as_u64().unwrap() > 0);
}
