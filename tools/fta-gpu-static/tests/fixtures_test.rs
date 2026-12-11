//! Fixtures (tests/fixtures) were built by nvcc 13.4 from kernels.cu, never executed:
//!   nvcc -arch=sm_120 -cubin -Xptxas -v -o kernels.sm_120.cubin kernels.cu 2> ptxas_v.log
//!   nvcc -gencode arch=compute_120,code=sm_120 -gencode arch=compute_89,code=sm_89 -fatbin -o kernels.fatbin kernels.cu
//!   nvcc -arch=sm_120 -o kernels_exe.exe main_fixture.cu
use fta_gpu_static::*;
use std::path::PathBuf;

fn fx(n: &str) -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(n) }
fn opts(sass: bool) -> Options { Options { sass, use_cache: false, ..Default::default() } }
fn have_nvdisasm() -> bool { cuda_tool("nvdisasm").is_some() }

#[test]
fn cubin_resources_match_ptxas() {
    let rep = analyze_path(&fx("kernels.sm_120.cubin"), &opts(false)).unwrap();
    assert_eq!(rep.cubins.len(), 1);
    let c = &rep.cubins[0];
    assert_eq!(c.arch, 120);
    let log = ptxas::parse(&String::from_utf8_lossy(&std::fs::read(fx("ptxas_v.log")).unwrap()));
    assert_eq!(log.len(), 6);
    for e in &log {
        let k = c.kernels.iter().find(|k| k.name == e.name).unwrap_or_else(|| panic!("missing {}", e.name));
        assert_eq!(k.regs, e.regs, "{} regs", e.name);
        assert_eq!(k.stack_frame_b, e.stack_frame_b, "{} stack", e.name);
        assert_eq!(k.smem_static_b, e.smem_b, "{} smem", e.name);
        assert_eq!(k.barriers, e.barriers, "{} barriers", e.name);
    }
    let sr = c.kernels.iter().find(|k| k.name == "_Z11smem_reducePKfPfi").unwrap();
    assert_eq!(sr.max_threads, Some([256, 1, 1]));
    let sp = c.kernels.iter().find(|k| k.name.contains("spill_heavy")).unwrap();
    assert_eq!(sp.max_threads, Some([1024, 1, 1]));
    assert_eq!(sp.cmem_b, 920); // cuobjdump -res-usage CONSTANT[0]:920
    assert_eq!(sp.user_cmem_b, 2048); // __constant__ float[512]
    assert_eq!(sp.spill_sites.as_ref().map(|v| v.len()), Some(180));
}

#[test]
fn spill_bytes_from_annotations_equal_ptxas() {
    if !have_nvdisasm() { eprintln!("skip: nvdisasm missing"); return; }
    let rep = analyze_path(&fx("kernels.sm_120.cubin"), &opts(true)).unwrap();
    let log = ptxas::parse(&String::from_utf8_lossy(&std::fs::read(fx("ptxas_v.log")).unwrap()));
    for k in &rep.cubins[0].kernels {
        let e = log.iter().find(|e| e.name == k.name).unwrap();
        assert_eq!((k.spill_store_b, k.spill_load_b), (e.spill_store_b, e.spill_load_b), "{}", k.name);
    }
}

#[test]
fn instruction_mix_and_flags() {
    if !have_nvdisasm() { eprintln!("skip: nvdisasm missing"); return; }
    let rep = analyze_path(&fx("kernels.sm_120.cubin"), &opts(true)).unwrap();
    let get = |n: &str| rep.cubins[0].kernels.iter().find(|k| k.name.contains(n)).unwrap();
    let v4 = get("copy_vec4");
    assert!(v4.mix.as_ref().unwrap().mem_variants.keys().any(|k| k.starts_with("LDG") && k.contains(".128")));
    assert!(!v4.flags.iter().any(|f| f.starts_with("no-vectorized")));
    assert!(get("copy_scalar").flags.iter().any(|f| f.starts_with("no-vectorized-global")));
    let sp = get("spill_heavy");
    assert!(sp.flags.iter().any(|f| f.starts_with("register-spill")));
    assert!(sp.flags.iter().any(|f| f.starts_with("local-memory")));
    let r = get("smem_reduce").mix.as_ref().unwrap();
    assert!(r.hist["BAR"] >= 1 && r.hist["SHFL"] >= 1 && r.hist["LDS"] >= 1 && r.hist["STS"] >= 1);
}

#[test]
fn fatbin_two_archs() {
    let rep = analyze_path(&fx("kernels.fatbin"), &opts(false)).unwrap();
    let mut archs: Vec<u32> = rep.cubins.iter().map(|c| c.arch).collect();
    archs.sort();
    assert_eq!(archs, vec![89, 120]);
    for c in &rep.cubins { assert_eq!(c.kernels.len(), 6, "sm_{}", c.arch); }
    let ks = rep.kernels_for(Some(100));
    assert_eq!(ks["_Z11copy_scalarPKfPfi"].arch, 89);
    assert_eq!(rep.kernels_for(None)["_Z11copy_scalarPKfPfi"].arch, 120);
}

#[test]
fn host_exe_embedded() {
    let rep = analyze_path(&fx("kernels_exe.exe"), &opts(false)).unwrap();
    let n: usize = rep.cubins.iter().map(|c| c.kernels.len()).sum();
    assert!(n >= 6, "{rep:?}");
}

#[test]
fn cache_hit() {
    let dir = std::env::temp_dir().join(format!("fta-static-cache-test-{}", std::process::id()));
    let o = Options { sass: false, use_cache: true, cache_dir: Some(dir.clone()), ptxas_log: None, ..Default::default() };
    let a = analyze_path(&fx("kernels.fatbin"), &o).unwrap();
    let t = std::time::Instant::now();
    let b = analyze_path(&fx("kernels.fatbin"), &o).unwrap();
    assert!(!a.cached && b.cached);
    assert_eq!(a.cubins, b.cubins);
    assert!(t.elapsed().as_millis() < 50);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn ptxas_log_overlay_and_collect() {
    let o = Options { sass: false, use_cache: false, cache_dir: None, ptxas_log: Some(fx("ptxas_v.log")), ..Default::default() };
    let mut s = fta_prof_model::Session::default();
    s.meta.sm = (12, 0);
    collect(&[fx("kernels.sm_120.cubin")], &o, &mut s).unwrap();
    let k = s.kernels.iter().find(|k| k.name.contains("spill_heavy")).unwrap();
    let si = k.static_info.as_ref().unwrap();
    assert_eq!((si.regs, si.spill_store_b, si.spill_load_b), (64, 360, 360));
    assert!(s.findings.iter().any(|f| f.id == "register-spill"));
}

#[test]
fn res_usage_fallback_parser() {
    let t = " Function _Z8dyn_smemPf:\n  REG:12 STACK:0 SHARED:1024 LOCAL:0 CONSTANT[0]:904 TEXTURE:0 SURFACE:0 SAMPLER:0\n";
    let k = parse_res_usage(t);
    assert_eq!(k[0].regs, 12);
    assert_eq!(k[0].cmem_b, 904);
}
