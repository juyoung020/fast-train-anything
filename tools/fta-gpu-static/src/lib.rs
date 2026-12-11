//! fta-gpu-static — static CUDA kernel analysis without running anything.
//!
//! Input: cubin, fatbin, or a host binary (exe/dll/so) with embedded fatbins.
//! * Resource usage (registers, stack/local, static smem, cmem, max threads, barriers)
//!   is decoded directly from the cubin ELF (`.text.*` sh_info, `.nv.info*`,
//!   `.nv.shared.*`, `.nv.constant*`). `cuobjdump` is used only when an image is
//!   compressed or ELF parsing fails.
//! * Instruction mix / spill bytes come from SASS via `nvdisasm` (optional; skipped
//!   if the tool is missing — `ptxas -v` logs can supply spill bytes instead).
//! * Results are cached by content hash, so repeat runs are ~free.

pub mod elf;
pub mod fatbin;
pub mod nvinfo;
pub mod ptxas;
pub mod sass;

use fta_prof_model::{Finding, KernelStat, Session, StaticInfo};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

const CACHE_VERSION: u32 = 1;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct KernelStatic {
    pub name: String,
    pub arch: u32,
    pub regs: u32,
    pub max_threads: Option<[u32; 3]>,
    pub reqntid: Option<[u32; 3]>,
    pub maxreg: Option<u32>,
    pub barriers: u32,
    /// per-thread stack frame (local memory) bytes
    pub stack_frame_b: u32,
    pub spill_load_b: u32,
    pub spill_store_b: u32,
    /// where spill numbers come from: "sass" (static LDL/STL bytes), "ptxas", or "none"
    pub spill_source: String,
    pub smem_static_b: u32,
    /// driver-reserved shared memory included in the ELF section (sm_90+: 1 KiB)
    pub smem_reserved_b: u32,
    /// constant bank 0 (params + driver) bytes
    pub cmem_b: u32,
    pub param_b: u32,
    /// module-level __constant__ bytes (bank 3) shared by all kernels in the cubin
    pub user_cmem_b: u32,
    pub code_b: u64,
    pub mix: Option<sass::Mix>,
    /// code offsets of spill/refill instructions (EIATTR 0x55 annotations), if emitted
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spill_sites: Option<Vec<u32>>,
    pub flags: Vec<String>,
    pub source: String,
}

impl KernelStatic {
    pub fn to_model(&self) -> StaticInfo {
        StaticInfo {
            regs: self.regs,
            spill_load_b: self.spill_load_b,
            spill_store_b: self.spill_store_b,
            smem_static_b: self.smem_static_b,
            cmem_b: self.cmem_b,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CubinReport {
    pub arch: u32,
    pub origin: String,
    pub kernels: Vec<KernelStatic>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Report {
    pub path: String,
    pub hash: String,
    pub cubins: Vec<CubinReport>,
    pub cached: bool,
}

impl Report {
    /// All kernels, best (highest arch <= `prefer_sm` if given) image first per name.
    pub fn kernels_for(&self, prefer_sm: Option<u32>) -> BTreeMap<String, &KernelStatic> {
        let mut m: BTreeMap<String, &KernelStatic> = BTreeMap::new();
        for c in &self.cubins {
            for k in &c.kernels {
                let ok = prefer_sm.map_or(true, |s| k.arch <= s);
                let better = match m.get(&k.name) {
                    None => true,
                    Some(o) => {
                        let o_ok = prefer_sm.map_or(true, |s| o.arch <= s);
                        (ok && !o_ok) || (ok == o_ok && k.arch > o.arch)
                    }
                };
                if better { m.insert(k.name.clone(), k); }
            }
        }
        m
    }
}

#[derive(Debug, Clone)]
pub struct Options {
    pub sass: bool,
    pub use_cache: bool,
    pub cache_dir: Option<PathBuf>,
    pub ptxas_log: Option<PathBuf>,
    /// disassemble every image (slow on big libraries); default: only the best arch
    pub sass_all: bool,
    /// device SM (e.g. 120) used to pick the image to disassemble (highest arch <= target)
    pub target_sm: Option<u32>,
}
impl Default for Options {
    fn default() -> Self { Options { sass: true, use_cache: true, cache_dir: None, ptxas_log: None, sass_all: false, target_sm: None } }
}

// ---------------------------------------------------------------- tools

pub fn cuda_tool(name: &str) -> Option<PathBuf> {
    let exe = if cfg!(windows) { format!("{name}.exe") } else { name.to_string() };
    for var in ["CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"] {
        if let Ok(p) = std::env::var(var) {
            let c = Path::new(&p).join("bin").join(&exe);
            if c.is_file() { return Some(c); }
        }
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for d in std::env::split_paths(&paths) {
            let c = d.join(&exe);
            if c.is_file() { return Some(c); }
        }
    }
    let c = Path::new("/usr/local/cuda/bin").join(&exe);
    if c.is_file() { Some(c) } else { None }
}

fn tmp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fta-gpu-static-{}-{}-{}", std::process::id(), tag,
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0)));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn nvdisasm(cubin: &[u8]) -> Result<String, String> {
    let tool = cuda_tool("nvdisasm").ok_or("nvdisasm not found")?;
    let d = tmp_dir("dis");
    let f = d.join("k.cubin");
    std::fs::write(&f, cubin).map_err(|e| e.to_string())?;
    let o = Command::new(tool).arg("-c").arg(&f).output().map_err(|e| e.to_string());
    let _ = std::fs::remove_dir_all(&d);
    let o = o?;
    if !o.status.success() { return Err(String::from_utf8_lossy(&o.stderr).into_owned()); }
    Ok(String::from_utf8_lossy(&o.stdout).into_owned())
}

/// Fallback: let cuobjdump extract (and decompress) all cubins.
fn cuobjdump_extract(path: &Path) -> Result<Vec<fatbin::Image>, String> {
    let tool = cuda_tool("cuobjdump").ok_or("cuobjdump not found")?;
    let d = tmp_dir("x");
    let abs = std::fs::canonicalize(path).map_err(|e| e.to_string())?;
    let o = Command::new(tool).current_dir(&d).arg("-xelf").arg("all").arg(&abs).output().map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    if o.status.success() {
        if let Ok(rd) = std::fs::read_dir(&d) {
            let mut files: Vec<_> = rd.flatten().map(|e| e.path()).collect();
            files.sort();
            for p in files {
                if let Ok(b) = std::fs::read(&p) {
                    let arch = elf::Elf::parse(&b).map(|e| e.sm_arch()).unwrap_or(0);
                    out.push(fatbin::Image { arch, data: b, compressed: false,
                        origin: format!("cuobjdump:{}", p.file_name().unwrap().to_string_lossy()) });
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&d);
    if out.is_empty() { Err(format!("cuobjdump -xelf failed: {}", String::from_utf8_lossy(&o.stderr))) } else { Ok(out) }
}

/// Fallback resource usage from `cuobjdump -res-usage` text.
pub fn parse_res_usage(text: &str) -> Vec<KernelStatic> {
    let mut out = Vec::new();
    let mut arch = 0;
    let mut name: Option<String> = None;
    for l in text.lines() {
        let t = l.trim();
        if t.starts_with("arch = sm_") { arch = t[10..].trim().parse().unwrap_or(0); }
        if let Some(n) = t.strip_prefix("Function ").and_then(|r| r.strip_suffix(':')) { name = Some(n.to_string()); continue; }
        if t.starts_with("REG:") {
            let Some(n) = name.take() else { continue };
            let mut k = KernelStatic { name: n, arch, source: "cuobjdump".into(), spill_source: "none".into(), ..Default::default() };
            for kv in t.split_whitespace() {
                let mut it = kv.splitn(2, ':');
                let (key, v) = (it.next().unwrap_or(""), it.next().unwrap_or("0").parse::<u32>().unwrap_or(0));
                match key { "REG" => k.regs = v, "STACK" => k.stack_frame_b = v, "SHARED" => k.smem_static_b = v,
                    "CONSTANT[0]" => k.cmem_b = v, _ => {} }
            }
            out.push(k);
        }
    }
    out
}

// ---------------------------------------------------------------- core

fn triple(a: &nvinfo::Attr) -> Option<[u32; 3]> {
    Some([a.u32_at(0)?, a.u32_at(1).unwrap_or(1), a.u32_at(2).unwrap_or(1)])
}

/// Decode one cubin image (direct ELF parse).
pub fn analyze_cubin(data: &[u8], arch_hint: u32, want_sass: bool) -> Result<CubinReport, String> {
    let e = elf::Elf::parse(data)?;
    if e.machine != elf::EM_CUDA { return Err(format!("ELF machine {} is not EM_CUDA", e.machine)); }
    let arch = if arch_hint != 0 { arch_hint } else { e.sm_arch() };
    let mut rep = CubinReport { arch, ..Default::default() };

    // global .nv.info: per-symbol FRAME_SIZE / MAX_STACK_SIZE / REGCOUNT
    let mut frame: BTreeMap<String, u32> = BTreeMap::new();
    let mut regcount: BTreeMap<String, u32> = BTreeMap::new();
    if let Some(s) = e.section(".nv.info") {
        match nvinfo::parse(e.bytes(s)) {
            Ok(attrs) => for a in attrs {
                let Some((sym, v)) = a.sym_val() else { continue };
                let Some(name) = e.symbols.get(sym as usize).map(|s| s.name.clone()) else { continue };
                match a.id {
                    nvinfo::FRAME_SIZE => { frame.insert(name, v); }
                    nvinfo::REGCOUNT => { regcount.insert(name, v); }
                    _ => {}
                }
            },
            Err(err) => rep.warnings.push(format!(".nv.info: {err}")),
        }
    }
    let user_cmem: u64 = e.sections.iter().filter(|s| s.name.starts_with(".nv.constant3") || s.name == ".nv.constant2")
        .map(|s| s.size).sum();
    let reserved = if arch >= 90 { 1024 } else { 0 };

    let mut kernels = Vec::new();
    for s in &e.sections {
        let Some(name) = s.name.strip_prefix(".text.") else { continue };
        // only entry kernels have a .nv.info.<name> section with EIATTR records
        let info = e.section(&format!(".nv.info.{name}"));
        let Some(info) = info else { continue };
        let mut k = KernelStatic { name: name.to_string(), arch, source: "elf".into(), spill_source: "none".into(), ..Default::default() };
        k.regs = regcount.get(name).copied().unwrap_or(s.info >> 24);
        k.code_b = s.size;
        k.stack_frame_b = frame.get(name).copied().unwrap_or(0);
        k.user_cmem_b = user_cmem as u32;
        match nvinfo::parse(e.bytes(info)) {
            Ok(attrs) => for a in &attrs {
                match a.id {
                    nvinfo::MAX_THREADS => k.max_threads = triple(a),
                    nvinfo::REQNTID => k.reqntid = triple(a),
                    nvinfo::MAXREG_COUNT => k.maxreg = Some(a.scalar()),
                    nvinfo::NUM_BARRIERS => k.barriers = a.scalar(),
                    nvinfo::CBANK_PARAM_SIZE => k.param_b = a.scalar(),
                    nvinfo::ANNOTATIONS => {
                        let mut sites = k.spill_sites.take().unwrap_or_default();
                        for r in a.data.chunks_exact(8) {
                            if u32::from_le_bytes(r[..4].try_into().unwrap()) == nvinfo::ANNOT_SPILL_REFILL {
                                sites.push(u32::from_le_bytes(r[4..].try_into().unwrap()));
                            }
                        }
                        sites.sort_unstable();
                        k.spill_sites = Some(sites);
                    }
                    _ => {}
                }
            },
            Err(err) => rep.warnings.push(format!(".nv.info.{name}: {err}")),
        }
        if let Some(sh) = e.section(&format!(".nv.shared.{name}")) {
            let sz = sh.size as u32;
            k.smem_reserved_b = reserved.min(sz);
            k.smem_static_b = sz - k.smem_reserved_b;
        }
        if let Some(c0) = e.section(&format!(".nv.constant0.{name}")) { k.cmem_b = c0.size as u32; }
        kernels.push(k);
    }

    if want_sass && !kernels.is_empty() {
        match nvdisasm(data) {
            Ok(text) => {
                let funcs = sass::split_functions(&text);
                for k in &mut kernels {
                    if let Some(ins) = funcs.get(&k.name) {
                        let m = sass::mix(ins, k.spill_sites.as_deref());
                        if k.spill_sites.is_some() || (m.ldl_bytes == 0 && m.stl_bytes == 0) {
                            k.spill_load_b = m.spill_ld_bytes as u32;
                            k.spill_store_b = m.spill_st_bytes as u32;
                            k.spill_source = "elf-annotations+sass".into();
                        } else {
                            // no annotations: all local traffic is an upper bound on spills
                            k.spill_load_b = m.ldl_bytes as u32;
                            k.spill_store_b = m.stl_bytes as u32;
                            k.spill_source = "sass-upper-bound".into();
                        }
                        k.mix = Some(m);
                    }
                }
            }
            Err(err) => rep.warnings.push(format!("sass skipped: {err}")),
        }
    }
    rep.kernels = kernels;
    Ok(rep)
}

/// Heuristic flags; call after spill numbers are final.
pub fn flag(k: &mut KernelStatic) {
    let mut f = Vec::new();
    if k.spill_load_b > 0 || k.spill_store_b > 0 {
        f.push(format!("register-spill: {} B stores / {} B loads per thread ({})", k.spill_store_b, k.spill_load_b, k.spill_source));
    }
    if k.stack_frame_b > 0 {
        f.push(format!("local-memory: {} B stack frame per thread", k.stack_frame_b));
    }
    if let Some(m) = &k.mix {
        if m.uncached_global_loads > 0 {
            f.push(format!("uncached-global-load: {} LDG with .STRONG.SYS/.CV/volatile semantics", m.uncached_global_loads));
        }
        let ldg = *m.hist.get("LDG").unwrap_or(&0);
        let stg = *m.hist.get("STG").unwrap_or(&0);
        let mem = ldg + stg;
        let wide = m.mem_variants.iter().filter(|(v, _)| (v.starts_with("LDG") || v.starts_with("STG")) && v.contains(".128")).count();
        if mem >= 2 && m.total > 0 && mem as f64 / m.total as f64 >= 0.08 && wide == 0 {
            f.push(format!("no-vectorized-global: {mem} LDG/STG ({:.0}% of instrs) and none are .128", 100.0 * mem as f64 / m.total as f64));
        }
    }
    if let Some(mt) = k.max_threads {
        let t = mt[0] * mt[1] * mt[2];
        if k.regs > 0 && t >= 1024 && k.regs * t > 65536 {
            f.push(format!("launch-bounds-reg-pressure: {} regs x {t} threads exceeds RF", k.regs));
        }
    }
    k.flags = f;
}

/// Overlay authoritative spill/stack numbers from a ptxas -v log.
pub fn apply_ptxas(rep: &mut Report, entries: &[ptxas::PtxasEntry]) {
    for c in &mut rep.cubins {
        for k in &mut c.kernels {
            let want = format!("sm_{}", k.arch);
            let e = entries.iter().find(|e| e.name == k.name && e.arch == want).or_else(|| entries.iter().find(|e| e.name == k.name));
            if let Some(e) = e {
                k.spill_load_b = e.spill_load_b;
                k.spill_store_b = e.spill_store_b;
                k.stack_frame_b = k.stack_frame_b.max(e.stack_frame_b);
                k.spill_source = "ptxas".into();
                if k.regs == 0 { k.regs = e.regs; }
                flag(k);
            }
        }
    }
}

// ---------------------------------------------------------------- cache

/// FNV-1a 64 over 8-byte words (fast enough: ~GB/s) + length.
pub fn content_hash(b: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut ch = b.chunks_exact(8);
    for c in &mut ch {
        h ^= u64::from_le_bytes(c.try_into().unwrap());
        h = h.wrapping_mul(0x100000001b3);
    }
    for &x in ch.remainder() { h ^= x as u64; h = h.wrapping_mul(0x100000001b3); }
    format!("{h:016x}-{:x}", b.len())
}

pub fn default_cache_dir() -> PathBuf {
    if let Ok(p) = std::env::var("FTA_PROF_CACHE") { return PathBuf::from(p).join("static"); }
    let base = std::env::var_os("LOCALAPPDATA").or_else(|| std::env::var_os("XDG_CACHE_HOME"))
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(std::env::temp_dir);
    base.join("fta-prof").join("static")
}

// ---------------------------------------------------------------- entry points

pub fn analyze_path(path: &Path, opt: &Options) -> Result<Report, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let hash = format!("{}-v{CACHE_VERSION}-{}", content_hash(&bytes), if !opt.sass { "n".to_string() } else if opt.sass_all { "sall".into() } else { format!("s{}", opt.target_sm.unwrap_or(0)) });
    let cache_file = opt.cache_dir.clone().unwrap_or_else(default_cache_dir).join(format!("{hash}.json"));
    let mut rep = if opt.use_cache {
        std::fs::read(&cache_file).ok().and_then(|b| serde_json::from_slice::<Report>(&b).ok())
    } else { None };
    if let Some(r) = &mut rep { r.cached = true; r.path = path.display().to_string(); }
    let mut rep = match rep {
        Some(r) => r,
        None => {
            let r = analyze_bytes(&bytes, path, opt)?;
            if opt.use_cache {
                let _ = std::fs::create_dir_all(cache_file.parent().unwrap());
                if let Ok(j) = serde_json::to_vec(&Report { hash: hash.clone(), ..r.clone() }) { let _ = std::fs::write(&cache_file, j); }
            }
            Report { hash, ..r }
        }
    };
    if let Some(log) = &opt.ptxas_log {
        let text = String::from_utf8_lossy(&std::fs::read(log).map_err(|e| format!("{}: {e}", log.display()))?).into_owned();
        apply_ptxas(&mut rep, &ptxas::parse(&text));
    }
    Ok(rep)
}

fn analyze_bytes(bytes: &[u8], path: &Path, opt: &Options) -> Result<Report, String> {
    let mut images = fatbin::extract(bytes);
    let mut warnings = Vec::new();
    if images.iter().any(|i| i.compressed) || images.is_empty() {
        match cuobjdump_extract(path) {
            Ok(x) => { images.retain(|i| !i.compressed); if images.is_empty() { images = x; } else {
                // keep direct images, add decompressed ones not already present
                for i in x { if !images.iter().any(|j| j.data == i.data) { images.push(i); } } } }
            Err(e) => { warnings.push(format!("compressed/absent cubins and fallback failed: {e}")); images.retain(|i| !i.compressed); }
        }
    }
    // analyze images in parallel (nvdisasm is the slow part)
    let archs: Vec<u32> = images.iter().map(|i| i.arch).collect();
    let sass_arch = opt.target_sm
        .and_then(|t| archs.iter().copied().filter(|&a| a <= t).max())
        .or_else(|| archs.iter().copied().max());
    let results: Vec<Result<CubinReport, String>> = std::thread::scope(|s| {
        let hs: Vec<_> = images.iter().map(|img| s.spawn(move || {
            let want = opt.sass && (opt.sass_all || Some(img.arch) == sass_arch);
            analyze_cubin(&img.data, img.arch, want).map(|mut r| { r.origin = img.origin.clone(); r })
        })).collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("panic".into()))).collect()
    });
    let mut cubins = Vec::new();
    for (img, r) in images.iter().zip(results) {
        match r {
            Ok(mut c) => { for k in &mut c.kernels { flag(k); } cubins.push(c) }
            Err(err) => {
                // last resort: cuobjdump -res-usage on this image
                let mut c = CubinReport { arch: img.arch, origin: img.origin.clone(), warnings: vec![format!("elf parse failed: {err}")], ..Default::default() };
                if let Some(t) = cuda_tool("cuobjdump") {
                    let d = tmp_dir("ru"); let f = d.join("k.cubin");
                    if std::fs::write(&f, &img.data).is_ok() {
                        if let Ok(o) = Command::new(t).arg("-res-usage").arg(&f).output() {
                            c.kernels = parse_res_usage(&String::from_utf8_lossy(&o.stdout));
                            for k in &mut c.kernels { if k.arch == 0 { k.arch = img.arch; } flag(k); }
                        }
                    }
                    let _ = std::fs::remove_dir_all(&d);
                }
                cubins.push(c);
            }
        }
    }
    if let Some(c) = cubins.first_mut() { c.warnings.extend(warnings); }
    Ok(Report { path: path.display().to_string(), hash: String::new(), cubins, cached: false })
}

/// Attach static info to the session's kernels (by mangled name; also matches demangled
/// names that contain the mangled identifier's base name) and emit findings.
pub fn collect(paths: &[PathBuf], opt: &Options, sink: &mut Session) -> Result<(), String> {
    let sm = if sink.meta.sm.0 > 0 { Some(sink.meta.sm.0 * 10 + sink.meta.sm.1) } else { None };
    let mut opt = opt.clone();
    if opt.target_sm.is_none() { opt.target_sm = sm; }
    let opt = &opt;
    for p in paths {
        let rep = analyze_path(p, opt)?;
        let ks = rep.kernels_for(sm);
        for (name, k) in &ks {
            let idx = sink.kernels.iter().position(|s| &s.name == name);
            let idx = match idx {
                Some(i) => i,
                None => { sink.kernels.push(KernelStat { name: name.clone(), ..Default::default() }); sink.kernels.len() - 1 }
            };
            sink.kernels[idx].static_info = Some(k.to_model());
            for f in &k.flags {
                let id = f.split(':').next().unwrap_or("static").to_string();
                let techniques = match id.as_str() {
                    "register-spill" | "local-memory" | "launch-bounds-reg-pressure" => vec!["register-pressure".into(), "launch-bounds".into()],
                    "no-vectorized-global" => vec!["vectorized-access".into()],
                    "uncached-global-load" => vec!["read-only-cache".into()],
                    _ => vec![],
                };
                sink.findings.push(Finding { id, severity: 0.0, where_: name.clone(), evidence: f.clone(), techniques, ..Default::default() });
            }
        }
    }
    Ok(())
}
