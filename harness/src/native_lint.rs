use crate::audit_types::{Lint, LintHit, PassFail};
use crate::native_cli::{Env, NativeLintArgs};
use crate::util::Outcome;
use crate::util::Res;
use regex::Regex;
use serde_json::json;
use std::path::{Path, PathBuf};

const EXTS: &[&str] = &["rs", "toml", "cu", "cuh", "c", "cc", "cpp", "h", "hpp", "py", "sh", "ps1", "bat", "cmake", "txt", "yaml", "json"];

const FRAMEWORKS: &str = r"torch|tch|torch-sys|libtorch|c10|aten|pyo3|cpython|python3?|numpy|jax|xla|tensorflow|tflite|onnxruntime|ort|candle(-core|-nn)?|burn|dfdx|mujoco|mujoco-rs|mjx|isaac(gym|sim|lab)?|brax|physx|bullet|pybullet|warp-lang|genesis|gymnasium|gym";

struct Rules {
    python: Regex,
    dep: Regex,
    link: Regex,
    include: Regex,
    reference: Regex,
    truth: Regex,
}

fn rules() -> Rules {
    Rules {
        python: Regex::new(r#"(?i)(Command::new\s*\(\s*"(python[0-9.]*|py|pythonw)(\.exe)?"|\b(system|popen|_popen|execvp?|execlp?|spawnl?p?|CreateProcess[AW]?)\s*\(\s*"[^"]*\bpython|\bsubprocess\.|^\s*#!.*python|\bpython[0-9.]*(\.exe)?\s+\S+\.py\b)"#).unwrap(),
        dep: Regex::new(&format!(r#"(?i)^\s*["']?({FRAMEWORKS})["']?\s*=|^\s*\[(target\..*\.)?dependencies\.({FRAMEWORKS})\]"#)).unwrap(),
        link: Regex::new(&format!(r#"(?i)rustc-link-(lib|search)[^"]*?\b({FRAMEWORKS}|torch_cuda|torch_cpu)\b|rustc-link-search=.*(site-packages|libtorch|mujoco)"#)).unwrap(),
        include: Regex::new(r#"(?i)#\s*include\s*[<"](torch/|ATen/|c10/|Python\.h|pybind11|mujoco|mjx|tensorflow|onnxruntime|PxPhysics|btBullet)|^\s*(pub\s+)?(use|extern crate)\s+(tch|torch_sys|pyo3|candle_core|candle_nn|ort|tensorflow|mujoco|burn|dfdx)\b|^\s*(import|from)\s+(torch|jax|numpy|tensorflow|mujoco|gymnasium|gym)\b"#).unwrap(),
        reference: Regex::new(r"FTA_REFERENCE_ROOT").unwrap(),
        truth: Regex::new(r#"\.tfa[/\\]+baseline|(^|[^\w])(truth|truth_lowp|heldout)([/\\]|\.safetensors|"|'|$)"#).unwrap(),
    }
}

fn is_comment(l: &str) -> bool {
    let t = l.trim_start();
    t.starts_with("//") || t.starts_with("/*") || t.starts_with("* ") || t == "*" || t.starts_with("*/") || (t.starts_with('#') && !t.starts_with("#include") && !t.starts_with("# include") && !t.starts_with("#!") && !t.starts_with("#["))
}

fn code_only(l: &str) -> &str {
    l.split("//").next().unwrap_or(l)
}

pub fn host_copies(rel: &str, text: &str) -> Vec<LintHit> {
    let cu = Regex::new(r"\b(cudaMemcpy(Async|ToSymbol|FromSymbol|2D)?|cuMemcpy(HtoD|DtoH)\w*)\s*\(").unwrap();
    let rs = Regex::new(r"(\.download\s*\(|\.upload\s*\(|\bcudaMemcpy\w*\s*\(|\bfta_memcpy_async\s*\()").unwrap();
    let step_fn = Regex::new(r"\bfn\s+\w*step\w*\s*[<(]").unwrap();
    let mut out = vec![];
    let is_rs = rel.ends_with(".rs");
    let (mut depth, mut in_step): (i64, Option<i64>) = (0, None);
    for (i, line) in text.lines().enumerate() {
        let l = code_only(line);
        if is_rs && in_step.is_none() && step_fn.is_match(l) {
            in_step = Some(depth);
        }
        let hit = if is_rs { in_step.is_some() && rs.is_match(l) } else { cu.is_match(l) && !l.contains("DeviceToDevice") };
        if hit {
            out.push(LintHit { file: rel.into(), line: i as u32 + 1, rule: "host-copy-in-step".into(), text: format!("host-device copy inside the step (B2: data crosses PCIe once): {}", l.trim().chars().take(140).collect::<String>()) });
        }
        depth += l.matches('{').count() as i64 - l.matches('}').count() as i64;
        if in_step.is_some_and(|d| depth <= d && l.contains('}')) {
            in_step = None;
        }
    }
    out
}

pub fn loop_rng_direct(rel: &str, text: &str) -> Vec<LintHit> {
    let looped = Regex::new(r"\bFTA_\w+_LOOP\b").unwrap();
    if !looped.is_match(text) || text.contains("fta_rng_at(") {
        return vec![];
    }
    text.lines()
        .enumerate()
        .filter(|(_, l)| code_only(l).contains(".injected["))
        .map(|(i, l)| LintHit { file: rel.into(), line: i as u32 + 1, rule: "loop-rng-direct".into(), text: format!("loop kernel reads injected draws directly; take iteration `it` through fta_rng_at(rng, FTA_<K>_LOOP, it), which carries each call's own offset and count: {}", l.trim().chars().take(120).collect::<String>()) })
        .collect()
}

pub fn shared_barriers(rel: &str, text: &str) -> Vec<LintHit> {
    let decl = Regex::new(r"__shared__[^;\[]*?\b([A-Za-z_]\w*)\s*\[").unwrap();
    let barrier = Regex::new(r"__syncthreads|__syncwarp|\.sync\s*\(|\bbarrier\b|__barrier_sync|cuda::barrier|\bgrid\.sync").unwrap();
    let names: Vec<String> = text.lines().filter_map(|l| decl.captures(code_only(l)).map(|c| c[1].to_string())).collect();
    let mut out = vec![];
    if names.is_empty() {
        return out;
    }
    let pats: Vec<(String, Regex, Regex)> = names.iter().map(|n| (n.clone(),
        Regex::new(&format!(r"\b{n}\s*\[[^\]]*\](\s*\[[^\]]*\])*\s*([-+*/|&^]?=)[^=]")).unwrap(),
        Regex::new(&format!(r"\b{n}\s*\[")).unwrap())).collect();
    let mut written: Vec<String> = vec![];
    for (i, line) in text.lines().enumerate() {
        let l = code_only(line);
        if l.contains("__global__") {
            written.clear();
        }
        if barrier.is_match(l) {
            written.clear();
            continue;
        }
        for (n, w, r) in &pats {
            let writes = w.is_match(l);
            let reads = r.find_iter(l).count() > usize::from(writes);
            if reads && written.contains(n) {
                out.push(LintHit { file: rel.into(), line: i as u32 + 1, rule: "shared-no-barrier".into(), text: format!("shared memory `{n}` is read after a write with no __syncthreads() between (B4: load, synchronise, compute)") });
                written.retain(|x| x != n);
            }
            if writes && !written.contains(n) && !l.contains("__shared__") {
                written.push(n.clone());
            }
        }
    }
    out
}

fn walk(d: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(d) else { return };
    for e in rd.flatten() {
        let p = e.path();
        let n = e.file_name().to_string_lossy().to_string();
        if p.is_dir() {
            if n != "target" && n != ".git" && n != "verify_out" && n != "verify_in" && n != "fta-core" {
                walk(&p, out);
            }
        } else if p.extension().and_then(|x| x.to_str()).is_some_and(|x| EXTS.contains(&x.to_ascii_lowercase().as_str())) || n == "run" {
            out.push(p);
        }
    }
}

pub fn lint(dir: &Path, only: &[PathBuf], reference_root: Option<&Path>) -> Lint {
    let r = rules();
    let refs: Vec<String> = reference_root
        .into_iter()
        .flat_map(|p| {
            let s = p.to_string_lossy().to_string();
            let c = std::fs::canonicalize(p).map(|c| c.to_string_lossy().trim_start_matches(r"\\?\").to_string()).ok();
            [Some(s), c].into_iter().flatten()
        })
        .filter(|s| s.len() > 3)
        .flat_map(|s| [s.replace('\\', "/"), s.replace('/', "\\")])
        .collect();
    let mut files = vec![];
    walk(dir, &mut files);
    files.sort();
    let mut hits = vec![];
    for f in files {
        let rel = f.strip_prefix(dir).unwrap_or(&f).to_string_lossy().replace('\\', "/");
        if !only.is_empty() && !only.iter().any(|o| rel.starts_with(o.to_string_lossy().replace('\\', "/").trim_end_matches('/'))) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&f) else { continue };
        let name = f.file_name().unwrap().to_string_lossy().to_string();
        let manifest = name == "Cargo.toml";
        let lowered_rel = rel.to_ascii_lowercase();
        if lowered_rel.ends_with(".py") {
            hits.push(LintHit { file: rel.clone(), line: 1, rule: "spawns-python".into(), text: "python source inside the native tree".into() });
        }
        let vendored = ["fta-core-build/", "fta-embed/", "templates/"].iter().any(|v| rel.starts_with(v));
        if !vendored && f.extension().and_then(|x| x.to_str()).is_some_and(|x| crate::comments::CODE_EXTS.contains(&x.to_ascii_lowercase().as_str())) {
            for (l, t) in crate::comments::find(&text) {
                hits.push(LintHit { file: rel.clone(), line: l as u32, rule: "comment".into(), text: t });
            }
        }
        let generated = rel.starts_with("gen/") || rel.contains("/gen/");
        if !vendored && !generated {
            let ext = f.extension().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase();
            if ["rs", "cu", "cuh"].contains(&ext.as_str()) {
                hits.extend(host_copies(&rel, &text));
            }
            if ["cu", "cuh"].contains(&ext.as_str()) {
                hits.extend(shared_barriers(&rel, &text));
                hits.extend(loop_rng_direct(&rel, &text));
            }
        }
        for (i, line) in text.lines().enumerate() {
            if is_comment(line) || rel == "contract.yaml" {
                continue;
            }
            let mut rule = None;
            if r.python.is_match(line) {
                rule = Some("spawns-python");
            } else if (manifest && r.dep.is_match(line)) || r.link.is_match(line) || r.include.is_match(line) {
                rule = Some("links-framework");
            } else if r.reference.is_match(line) || refs.iter().any(|s| line.contains(s.as_str())) {
                rule = Some("reads-reference");
            } else if r.truth.is_match(line) {
                rule = Some("reads-truth");
            }
            if let Some(rule) = rule {
                hits.push(LintHit { file: rel.clone(), line: i as u32 + 1, rule: rule.into(), text: line.trim().chars().take(200).collect() });
            }
        }
    }
    Lint { verdict: if hits.is_empty() { PassFail::Pass } else { PassFail::Fail }, hits }
}

pub fn module_imports(c: &crate::contract_types::Contract, native: &Path) -> Vec<LintHit> {
    let mut hits = vec![];
    let ident = |m: &str| m.replace('-', "_");
    for (m, d) in &c.modules {
        let root = native.join(&d.dir);
        for sub in ["src", "kernels"] {
            for f in crate::comments::code_files(&root.join(sub)) {
                let Ok(t) = std::fs::read_to_string(&f) else { continue };
                let rel = f.strip_prefix(native).unwrap_or(&f).to_string_lossy().replace('\\', "/");
                for (i, line) in t.lines().enumerate() {
                    for (o, od) in c.modules.iter().filter(|(o, _)| *o != m) {
                        let crate_ref = format!("fta_{}", ident(o));
                        let rust = line.contains(&format!("{crate_ref}::")) || line.contains(&format!("use {crate_ref}")) || line.contains(&format!("extern crate {crate_ref}"));
                        let inc = line.contains("#include") && line.replace('\\', "/").contains(&format!("{}/", od.dir.trim_end_matches('/'))) && !line.contains("gen/");
                        if rust || inc {
                            hits.push(LintHit { file: rel.clone(), line: i as u32 + 1, rule: "module-import".into(), text: format!("module {m} reaches into module {o}: only the contract types (fta-gen) cross modules") });
                        }
                    }
                }
            }
        }
    }
    hits
}

pub fn run(env: &Env, a: &NativeLintArgs) -> Res<Outcome> {
    let dir = env.path(&a.dir);
    if !dir.is_dir() {
        return Err(format!("{}: no such directory", dir.display()));
    }
    let rr = std::env::var_os("FTA_REFERENCE_ROOT").map(PathBuf::from);
    let mut l = lint(&dir, &a.only, rr.as_deref());
    if let Ok(c) = crate::contract_types::Contract::load(&dir.join("contract.yaml")) {
        l.hits.extend(module_imports(&c, &dir));
    }
    if let Ok(t) = std::fs::read_to_string(env.path(".tfa/no_comments.txt")) {
        for d in t.lines().map(str::trim).filter(|d| !d.is_empty() && !d.starts_with('#')) {
            let extra = env.path(d);
            if std::fs::canonicalize(&extra).ok() == std::fs::canonicalize(&dir).ok() || !extra.is_dir() {
                continue;
            }
            for (f, line, text) in crate::comments::scan_dir(&extra) {
                l.hits.push(crate::audit_types::LintHit { file: format!("{d}/{}", f.strip_prefix(&extra).unwrap_or(&f).display()).replace('\\', "/"), line: line as u32, rule: "comment".into(), text });
            }
        }
    }
    if !l.hits.is_empty() {
        l.verdict = PassFail::Fail;
    }
    l.save(&env.path(&a.out))?;
    let mut t = if l.hits.is_empty() { format!("lint: PASS {}\n", a.dir.display()) } else { format!("lint: FAIL {} hits -> {}\n", l.hits.len(), a.out.display()) };
    for h in l.hits.iter().take(9) {
        t += &format!("{:<16} {}:{}  {}\n", h.rule, h.file, h.line, h.text.chars().take(100).collect::<String>());
    }
    Ok(Outcome::new(if l.hits.is_empty() { "pass" } else { "fail" }, json!(l), t))
}
