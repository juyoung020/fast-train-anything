use crate::native_cli::{paths, Env, NativeResourcesArgs};
use crate::util::Outcome;
use crate::util::Res;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const RESOURCES: &str = ".tfa/native/resources.json";

#[derive(Serialize, Deserialize, Debug, Clone, Copy, Default, PartialEq, Eq)]
#[serde(default)]
pub struct KernelRes {
    pub regs: u32,
    pub stack_bytes: u32,
    pub spill_store_bytes: u32,
    pub spill_load_bytes: u32,
    pub smem_bytes: u32,
    pub cmem_bytes: u32,
}

impl KernelRes {
    fn merge(&mut self, o: &KernelRes) {
        self.regs = self.regs.max(o.regs);
        self.stack_bytes = self.stack_bytes.max(o.stack_bytes);
        self.spill_store_bytes = self.spill_store_bytes.max(o.spill_store_bytes);
        self.spill_load_bytes = self.spill_load_bytes.max(o.spill_load_bytes);
        self.smem_bytes = self.smem_bytes.max(o.smem_bytes);
        self.cmem_bytes = self.cmem_bytes.max(o.cmem_bytes);
    }
    pub fn local_bytes(&self) -> u32 {
        self.stack_bytes + self.spill_store_bytes
    }
}

pub fn demangle(sym: &str) -> String {
    let Some(mut r) = sym.strip_prefix("_Z") else { return sym.to_string() };
    r = r.trim_start_matches('L');
    let nested = r.starts_with('N');
    if nested {
        r = r[1..].trim_start_matches(['K', 'V', 'r']);
    }
    let mut last: Option<&str> = None;
    loop {
        let digits: String = r.chars().take_while(|c| c.is_ascii_digit()).collect();
        let Ok(n) = digits.parse::<usize>() else { break };
        let rest = &r[digits.len()..];
        if rest.len() < n {
            break;
        }
        last = Some(&rest[..n]);
        r = &rest[n..];
        if !nested {
            break;
        }
    }
    last.map(str::to_string).unwrap_or_else(|| sym.to_string())
}

pub fn parse(text: &str) -> BTreeMap<String, KernelRes> {
    let entry = Regex::new(r"Compiling entry function '([^']+)'").unwrap();
    let props = Regex::new(r"Function properties for (\S+)").unwrap();
    let frame = Regex::new(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads").unwrap();
    let used = Regex::new(r"Used (\d+) registers").unwrap();
    let smem = Regex::new(r"(\d+) bytes smem").unwrap();
    let cmem = Regex::new(r"(\d+) bytes cmem\[\d+\]").unwrap();
    let mut frames: BTreeMap<String, (u32, u32, u32)> = BTreeMap::new();
    let mut entries: Vec<(String, KernelRes)> = vec![];
    let mut cur: Option<usize> = None;
    let mut prop: Option<String> = None;
    let n = |s: &str| s.parse::<u32>().unwrap_or(0);
    for line in text.lines() {
        if let Some(c) = entry.captures(line) {
            entries.push((c[1].to_string(), KernelRes::default()));
            cur = Some(entries.len() - 1);
            prop = None;
            continue;
        }
        if let Some(c) = props.captures(line) {
            prop = Some(c[1].to_string());
            continue;
        }
        if let Some(c) = frame.captures(line) {
            if let Some(p) = prop.take() {
                let f = (n(&c[1]), n(&c[2]), n(&c[3]));
                if let Some(i) = cur.filter(|i| entries[*i].0 == p) {
                    let e = &mut entries[i].1;
                    e.stack_bytes = f.0;
                    e.spill_store_bytes = f.1;
                    e.spill_load_bytes = f.2;
                }
                frames.insert(p, f);
            }
            continue;
        }
        if let Some(c) = used.captures(line) {
            let Some(i) = cur else { continue };
            let f = frames.get(&entries[i].0).copied();
            let e = &mut entries[i].1;
            e.regs = n(&c[1]);
            e.smem_bytes = smem.captures(line).map(|c| n(&c[1])).unwrap_or(0);
            e.cmem_bytes = cmem.captures_iter(line).map(|c| n(&c[1])).sum();
            if let Some(f) = f {
                e.stack_bytes = e.stack_bytes.max(f.0);
                e.spill_store_bytes = e.spill_store_bytes.max(f.1);
                e.spill_load_bytes = e.spill_load_bytes.max(f.2);
            }
        }
    }
    let mut out: BTreeMap<String, KernelRes> = BTreeMap::new();
    for (sym, r) in entries {
        out.entry(demangle(&sym)).or_default().merge(&r);
    }
    out
}

pub fn map_names(raw: &BTreeMap<String, KernelRes>, names: &[String]) -> BTreeMap<String, KernelRes> {
    let mut out: BTreeMap<String, KernelRes> = BTreeMap::new();
    for (k, r) in raw {
        let key = crate::gap::owner(names, k).cloned().unwrap_or_else(|| k.clone());
        out.entry(key).or_default().merge(r);
    }
    out
}

pub fn load(project: &Path) -> Option<BTreeMap<String, KernelRes>> {
    std::fs::read_to_string(project.join(RESOURCES)).ok().and_then(|t| serde_json::from_str(&t).ok())
}

pub fn cu_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = vec![];
    let Ok(rd) = std::fs::read_dir(dir) else { return out };
    for e in rd.flatten() {
        let p = e.path();
        let name = e.file_name().to_string_lossy().to_string();
        if p.is_dir() {
            if name != "target" && !name.starts_with('.') {
                out.extend(cu_files(&p));
            }
        } else if name.ends_with(".cu") {
            out.push(p);
        }
    }
    out.sort();
    out
}

fn mtime(p: &Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(p).and_then(|m| m.modified()).ok()
}

pub fn stale(project: &Path) -> bool {
    let files = cu_files(&project.join(paths::NATIVE));
    if files.is_empty() {
        return false;
    }
    let Some(t) = mtime(&project.join(RESOURCES)) else { return true };
    files.iter().any(|f| mtime(f).is_some_and(|m| m > t))
}

fn nvcc() -> Option<PathBuf> {
    let exe = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };
    std::env::var_os("CUDA_PATH").map(|r| PathBuf::from(r).join("bin").join(exe)).filter(|p| p.is_file()).or_else(|| crate::util::which("nvcc"))
}

fn msvc_env() -> Res<BTreeMap<String, String>> {
    if !cfg!(windows) || crate::util::which("cl").is_some() {
        return Ok(BTreeMap::new());
    }
    let vswhere = PathBuf::from(std::env::var("ProgramFiles(x86)").unwrap_or_else(|_| r"C:\Program Files (x86)".into())).join(r"Microsoft Visual Studio\Installer\vswhere.exe");
    let o = Command::new(&vswhere)
        .args(["-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"])
        .output()
        .map_err(|e| format!("cl.exe not on PATH and vswhere failed: {e}"))?;
    let vs = String::from_utf8_lossy(&o.stdout).lines().next().unwrap_or("").trim().to_string();
    if vs.is_empty() {
        return Err("no Visual Studio with C++ tools found; nvcc needs cl.exe".into());
    }
    let script = std::env::temp_dir().join(format!("tfa_vcvars_{}.cmd", std::process::id()));
    std::fs::write(&script, format!("@call \"{}\" >nul\r\n@set\r\n", PathBuf::from(&vs).join(r"VC\Auxiliary\Build\vcvars64.bat").display())).map_err(|e| e.to_string())?;
    let o = Command::new("cmd").arg("/c").arg(&script).output().map_err(|e| format!("vcvars64: {e}"))?;
    let _ = std::fs::remove_file(&script);
    if !o.status.success() {
        return Err(format!("vcvars64.bat failed: {}", String::from_utf8_lossy(&o.stderr)));
    }
    Ok(String::from_utf8_lossy(&o.stdout).lines().filter_map(|l| l.split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect())
}

pub fn compile_log(files: &[PathBuf], includes: &[PathBuf], sm: u32) -> Res<String> {
    let nv = nvcc().ok_or("nvcc not found (CUDA_PATH or PATH)")?;
    let env = msvc_env()?;
    let tmp = std::env::temp_dir().join(format!("tfa_ptxas_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
    let arch = if sm > 0 { format!("-arch=sm_{sm}") } else { "-arch=native".into() };
    let mut log = String::new();
    let mut inc: Vec<PathBuf> = files.iter().filter_map(|f| f.parent().map(Path::to_path_buf)).chain(includes.iter().cloned()).collect();
    inc.sort();
    inc.dedup();
    let mut res = Ok(());
    for (i, f) in files.iter().enumerate() {
        let mut c = Command::new(&nv);
        c.envs(&env).args(["-cubin", "-std=c++17", "--expt-relaxed-constexpr", "-O3", "-Xptxas", "-v"]).arg(&arch);
        if cfg!(windows) {
            c.args(["-Xcompiler", "/utf-8"]);
        }
        c.args(std::env::var("FTA_NVCC_FLAGS").unwrap_or_default().split_whitespace());
        for d in &inc {
            c.arg("-I").arg(d);
        }
        c.arg("-o").arg(tmp.join(format!("{i}.cubin"))).arg(f);
        let o = c.output().map_err(|e| format!("nvcc: {e}"))?;
        let text = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
        if !o.status.success() {
            res = Err(format!("nvcc failed on {}:\n{}", f.display(), crate::util::clip(&text, 2000)));
            break;
        }
        log += &text;
    }
    let _ = std::fs::remove_dir_all(&tmp);
    res.map(|_| log)
}

fn contract_names(project: &Path) -> Vec<String> {
    crate::contract_types::Contract::load(&project.join(paths::CONTRACT)).map(|c| c.kernels.into_iter().map(|k| k.name).collect()).unwrap_or_default()
}

pub fn sol_sm(project: &Path) -> u32 {
    std::fs::read_to_string(project.join(paths::SOL)).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()).and_then(|v| v["device"]["sm"].as_u64()).unwrap_or(0) as u32
}

pub fn write(project: &Path, log: &str) -> Res<BTreeMap<String, KernelRes>> {
    let m = map_names(&parse(log), &contract_names(project));
    crate::util::write_json(&project.join(RESOURCES), &serde_json::to_value(&m).map_err(|e| e.to_string())?)?;
    Ok(m)
}

pub fn measure(project: &Path, plugin_root: Option<&Path>, sm: u32) -> Res<BTreeMap<String, KernelRes>> {
    let log = tree_log(&project.join(paths::NATIVE), plugin_root, sm)?;
    write(project, &log)
}

fn tree_log(dir: &Path, plugin_root: Option<&Path>, sm: u32) -> Res<String> {
    let files = cu_files(dir);
    if files.is_empty() {
        return Err(format!("no .cu files under {}", dir.display()));
    }
    let inc: Vec<PathBuf> = plugin_root.map(|r| r.join("native/fta-core/kernels")).filter(|p| p.is_dir()).into_iter().collect();
    compile_log(&files, &inc, sm)
}

pub fn run(env: &Env, a: &NativeResourcesArgs) -> Res<Outcome> {
    let m = match &a.log {
        Some(p) => write(&env.project, &std::fs::read_to_string(env.path(p)).map_err(|e| format!("{}: {e}", p.display()))?)?,
        None if a.dir.is_some() => {
            let sm = a.sm.unwrap_or_else(|| sol_sm(&env.project));
            let root = env.plugin_root().ok();
            match tree_log(&env.path(a.dir.as_ref().unwrap()), root.as_deref(), sm) {
                Ok(log) => map_names(&parse(&log), &contract_names(&env.project)),
                Err(e) => return Ok(Outcome::fail(&e, "install the CUDA toolkit (nvcc)")),
            }
        }
        None => {
            let sm = a.sm.unwrap_or_else(|| sol_sm(&env.project));
            let root = env.plugin_root().ok();
            match measure(&env.project, root.as_deref(), sm) {
                Ok(m) => m,
                Err(e) => return Ok(Outcome::fail(&e, "install the CUDA toolkit (nvcc) or pass --log <saved nvcc -Xptxas -v output>")),
            }
        }
    };
    let mut text = format!("ptxas resources for {} kernels -> {RESOURCES}\n", m.len());
    for (k, r) in &m {
        text += &format!("{k}: {} regs, {} B stack, {}/{} B spill st/ld, {} B smem\n", r.regs, r.stack_bytes, r.spill_store_bytes, r.spill_load_bytes, r.smem_bytes);
    }
    Ok(Outcome::info(json!({"path": RESOURCES, "kernels": m}), text))
}

#[cfg(test)]
mod tests {
    use super::*;

    const CUDA12: &str = "ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z15sim_step_kernelPfPKfi' for 'sm_89'
ptxas info    : Function properties for _Z15sim_step_kernelPfPKfi
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 40 registers, 4096 bytes smem, 372 bytes cmem[0]
ptxas info    : Function properties for _Z9helper_fnf
    16 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Compiling entry function '_ZN3fta12policy_fwd_kILi4EEEvPfS1_' for 'sm_89'
ptxas info    : Function properties for _ZN3fta12policy_fwd_kILi4EEEvPfS1_
    296 bytes stack frame, 280 bytes spill stores, 316 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 380 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compiling entry function 'adamw_kernel' for 'sm_89'
ptxas info    : Function properties for adamw_kernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 18 registers, used 0 barriers, 400 bytes cmem[0]
";

    const TWO_ARCHS: &str = "ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z8k_reducePKfPfi' for 'sm_80'
ptxas info    : Function properties for _Z8k_reducePKfPfi
    8 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers, 1024 bytes smem, 368 bytes cmem[0]
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z8k_reducePKfPfi' for 'sm_90'
ptxas info    : Function properties for _Z8k_reducePKfPfi
    8 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 38 registers, 1024 bytes smem, 368 bytes cmem[0]
";

    const CUDA13_SM120: &str = "ptxas info    : Overriding maximum register limit 256 for '_ZN3fta12policy_fwd_kILi4EEEvPfPKf' with  32 of maxrregcount option
ptxas info    : Overriding maximum register limit 256 for '_Z15sim_step_kernelPf' with  32 of maxrregcount option
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_ZN3fta12policy_fwd_kILi4EEEvPfPKf' for 'sm_120'
ptxas info    : Function properties for _ZN3fta12policy_fwd_kILi4EEEvPfPKf
    1024 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers, used 0 barriers, 1024 bytes cumulative stack size
ptxas info    : Compile time = 0.000 ms
ptxas info    : Compiling entry function '_Z15sim_step_kernelPf' for 'sm_120'
ptxas info    : Function properties for _Z15sim_step_kernelPf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 10 registers, used 1 barriers, 4096 bytes smem
ptxas info    : Compile time = 0.000 ms
";

    #[test]
    fn parses_cuda13_output() {
        let m = parse(CUDA13_SM120);
        assert_eq!(m.len(), 2);
        assert_eq!((m["policy_fwd_k"].regs, m["policy_fwd_k"].stack_bytes, m["policy_fwd_k"].smem_bytes), (32, 1024, 0));
        assert_eq!((m["sim_step_kernel"].regs, m["sim_step_kernel"].smem_bytes, m["sim_step_kernel"].cmem_bytes), (10, 4096, 0));
    }

    #[test]
    fn demangles() {
        assert_eq!(demangle("_Z15sim_step_kernelPfPKfi"), "sim_step_kernel");
        assert_eq!(demangle("_ZN3fta12policy_fwd_kILi4EEEvPfS1_"), "policy_fwd_k");
        assert_eq!(demangle("_ZL6k_tailv"), "k_tail");
        assert_eq!(demangle("adamw_kernel"), "adamw_kernel");
    }

    #[test]
    fn parses_cuda12_output() {
        let m = parse(CUDA12);
        assert_eq!(m.len(), 3);
        let s = m["sim_step_kernel"];
        assert_eq!((s.regs, s.smem_bytes, s.cmem_bytes, s.stack_bytes), (40, 4096, 372, 0));
        let p = m["policy_fwd_k"];
        assert_eq!((p.regs, p.stack_bytes, p.spill_store_bytes, p.spill_load_bytes, p.smem_bytes, p.cmem_bytes), (255, 296, 280, 316, 0, 388));
        assert_eq!(m["adamw_kernel"].regs, 18);
        assert!(!m.contains_key("helper_fn"));
    }

    #[test]
    fn merges_archs_by_max() {
        let m = parse(TWO_ARCHS);
        assert_eq!(m["k_reduce"].regs, 38);
        assert_eq!(m["k_reduce"].stack_bytes, 8);
    }

    #[test]
    fn maps_to_contract_names() {
        let names: Vec<String> = ["sim_step", "policy_fwd", "adamw"].iter().map(|s| s.to_string()).collect();
        let m = map_names(&parse(CUDA12), &names);
        assert_eq!(m.keys().cloned().collect::<Vec<_>>(), vec!["adamw", "policy_fwd", "sim_step"]);
        assert_eq!(m["policy_fwd"].regs, 255);
        let j = serde_json::to_value(&m).unwrap();
        assert_eq!(j["sim_step"]["smem_bytes"], 4096);
        assert_eq!(j["sim_step"]["spill_load_bytes"], 0);
    }
}
