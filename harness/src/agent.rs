//! Agent-facing commands: doctor, setup, profile, plan, explain, check, go, port (delegation).
use crate::benchx;
use crate::unit::{self, Outcome};
use crate::util::*;
use serde_json::{json, Value as J};
use std::fs;
use std::path::{Path, PathBuf};

// ------------------------------------------------------------------ doctor
pub fn doctor(project: &Path, fix: bool) -> Outcome {
    let ver = |prog: &str, args: &[&str]| -> Option<String> {
        let p = which(prog)?;
        let o = std::process::Command::new(p).args(args).output().ok()?;
        let s = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
        Some(s.lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim().to_string())
    };
    let py = if which("python").is_some() { "python" } else { "python3" };
    let mut items = vec![];
    let mut add = |name: &str, v: Option<String>, required: bool, fix: &str| {
        items.push(json!({"tool": name, "ok": v.is_some(), "version": v, "required": required, "fix": fix}));
    };
    add("cargo", ver("cargo", &["--version"]), true, "install Rust: https://rustup.rs");
    add("python", ver(py, &["--version"]), false, "needed only for Python units (the shim)");
    add("numpy", ver(py, &["-c", "import numpy;print('numpy',numpy.__version__)"]), false, "pip install numpy (shim tensor encoding)");
    add("torch", ver(py, &["-c", "import torch;print('torch',torch.__version__)"]), false, "only for torch units");
    add("nvcc", ver("nvcc", &["--version"]).map(|_| ver("nvcc", &["--version"]).unwrap_or_default()), false, "CUDA toolkit, only for CUDA kernels");
    add("nsys", ver("nsys", &["--version"]), false, "Nsight Systems, for GPU timelines");
    add("ncu", ver("ncu", &["--version"]), false, "Nsight Compute, for kernel metrics");
    add("nvidia-smi", ver("nvidia-smi", &["--query-gpu=name,driver_version", "--format=csv,noheader"]), false, "NVIDIA driver");
    add("claude", ver("claude", &["--version"]), false, "for `tfa go --agent claude` and `tfa setup`");
    add("codex", ver("codex", &["--version"]), false, "for `tfa go --agent codex`");
    add("rust-anything", ver("rust-anything", &["--version"]), false, "cargo install rust-anything (only for `tfa port --backend rust-anything`)");
    add("fast-anything", ver("fast-anything", &["--version"]), false, "npm i -g @el4cteo/fast-anything (only for `tfa port --backend fast-anything`)");
    // GPU occupancy by other jobs (query only)
    let busy = which("nvidia-smi").and_then(|_| {
        let o = std::process::Command::new("nvidia-smi").args(["--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"]).output().ok()?;
        // WDDM lists every desktop app; keep only processes outside Windows/system app folders
        let keep: Vec<&str> = String::from_utf8_lossy(&o.stdout).lines().map(str::trim).filter(|l| !l.is_empty() && !l.contains("\\Windows\\") && !l.contains("WindowsApps") && !l.contains("Insufficient Permissions") && !l.contains("Program Files")).collect::<Vec<_>>().into_iter().map(|s| Box::leak(s.to_string().into_boxed_str()) as &str).collect();
        Some(keep.join("\n"))
    });
    for (name, v, required, fix) in system_checks(fix) {
        add(name, v, required, &fix);
    }
    let home = dirs_home().unwrap_or_default();
    let registered = fs::read_to_string(home.join(".claude.json")).unwrap_or_default().contains("\"tfa\"")
        || fs::read_to_string(home.join(".claude").join("plugins").join("installed_plugins.json")).unwrap_or_default().contains("fast-train-anything");
    let ok = items.iter().filter(|i| i["required"] == json!(true)).all(|i| i["ok"] == json!(true));
    let mut text = String::new();
    for i in &items {
        text.push_str(&format!("  {} {:<14} {}\n", if i["ok"] == json!(true) { "ok  " } else { "--  " }, i["tool"].as_str().unwrap_or(""), i["version"].as_str().map(|s| clip(s, 70)).unwrap_or_else(|| format!("missing — {}", i["fix"].as_str().unwrap_or("")))));
    }
    if let Some(b) = busy.as_ref().filter(|b| !b.is_empty()) {
        text.push_str(&format!("  GPU in use by other processes (do not benchmark GPU now):\n    {}\n", b.replace('\n', "\n    ")));
    }
    text.push_str(&format!("  MCP registered in Claude Code: {registered} (fix: install the fast-train-anything plugin, or `tfa setup`)\n  project .tfa: {}\n", unit::list_units(project).len()));
    Outcome::new(if ok { "pass" } else { "fail" }, json!({"tools": items, "gpu_processes": busy, "claude_mcp_registered": registered, "units": unit::list_units(project)}), text)
}

/// Read a REG_DWORD (Windows only).
fn reg_dword(key: &str, value: &str) -> Option<u32> {
    if !cfg!(windows) {
        return None;
    }
    let o = std::process::Command::new("reg").args(["query", key, "/v", value]).output().ok()?;
    let s = String::from_utf8_lossy(&o.stdout);
    let hex = s.lines().find(|l| l.contains("REG_DWORD"))?.split_whitespace().last()?.trim_start_matches("0x").to_string();
    u32::from_str_radix(&hex, 16).ok()
}

/// CUDA toolkit, GPU counter permission, TdrDelay, plugin binaries, embedding model:
/// (name, Some(detail) when ok, required, fix).
fn system_checks(fix: bool) -> Vec<(&'static str, Option<String>, bool, String)> {
    let mut out = vec![];
    // CUDA toolkit root
    let cuda = std::env::var_os("CUDA_PATH").map(PathBuf::from).filter(|p| p.join("include").join("cuda.h").exists());
    out.push(("CUDA_PATH", cuda.map(|p| p.display().to_string()), false, "install the CUDA toolkit (https://developer.nvidia.com/cuda-downloads) and set CUDA_PATH; without it kernels and fta-embed build CPU-only".to_string()));
    // GPU performance counters (CUPTI range profiler / fta-prof deep mode)
    let counters = if cfg!(windows) {
        match reg_dword(r"HKLM\SYSTEM\CurrentControlSet\Services\nvlddmkm\Global\NVTweak", "RmProfilingAdminOnly") {
            Some(0) => Some("all users (RmProfilingAdminOnly=0)".to_string()),
            _ => None,
        }
    } else {
        let p = fs::read_to_string("/proc/driver/nvidia/params").unwrap_or_default();
        p.lines().find(|l| l.starts_with("RmProfilingAdminOnly")).filter(|l| l.trim_end().ends_with(": 0")).map(|_| "all users (RmProfilingAdminOnly: 0)".to_string())
    };
    let counters_fix = if cfg!(windows) {
        r#"NVIDIA Control Panel > Desktop > Enable Developer Settings, then Developer > Manage GPU Performance Counters > "Allow access to all users"; or (admin) reg add "HKLM\SYSTEM\CurrentControlSet\Services\nvlddmkm\Global\NVTweak" /v RmProfilingAdminOnly /t REG_DWORD /d 0 /f, then reboot"#
    } else {
        "echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-prof.conf, rebuild initramfs, reboot"
    };
    out.push(("gpu-counters", counters, false, format!("{counters_fix} (needed for fta-prof deep/metrics mode; trace mode works without)")));
    // TDR delay: long kernels during deep replay
    if cfg!(windows) {
        let key = r"HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers";
        let v = reg_dword(key, "TdrDelay");
        out.push(("TdrDelay", v.filter(|&d| d >= 10).map(|d| format!("{d} s")), false, format!(r#"currently {} — (admin) reg add "{key}" /v TdrDelay /t REG_DWORD /d 60 /f, then reboot; the 2 s default can reset the driver during kernel replay"#, v.map(|d| format!("{d} s")).unwrap_or_else(|| "unset (2 s default)".into()))));
    }
    // plugin binaries next to tfa: fta-prof + injection libraries
    let dir = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)).unwrap_or_default();
    let lib = |n: &str| if cfg!(windows) { format!("{n}.dll") } else { format!("lib{n}.so") };
    let prof = which("fta-prof").or_else(|| Some(dir.join(if cfg!(windows) { "fta-prof.exe" } else { "fta-prof" })).filter(|p| p.exists()));
    out.push(("fta-prof", prof.as_ref().map(|p| p.display().to_string()), true, "bash <plugin>/scripts/install.sh (prebuilt release, else cargo build)".to_string()));
    let pdir = prof.as_ref().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or(dir);
    for n in ["fta_gpu_trace", "fta_gpu_metrics_inject", "fta_sanitizer"] {
        let f = pdir.join(lib(n));
        let name: &'static str = Box::leak(lib(n).into_boxed_str());
        out.push((name, Some(f.display().to_string()).filter(|_| f.exists()), false, "bash <plugin>/scripts/install.sh (GPU timeline / metrics / sanitizer injection)".to_string()));
    }
    // embedding model for dense ontology search
    let mdir = fta_embed::default_model_dir();
    let have = |d: &Path| d.join("model.safetensors").exists() && d.join("tokenizer.json").exists();
    let dl = format!("hf download google/embeddinggemma-2 --local-dir \"{}\" (accept the Gemma license on huggingface.co and `hf auth login` first; or set TFA_EMBED_MODEL)", mdir.display());
    if fix && !have(&mdir) {
        let hf = ["hf", "huggingface-cli"].into_iter().find(|p| which(p).is_some());
        if let Some(hf) = hf {
            let _ = std::process::Command::new(resolve_prog(hf)).args(["download", "google/embeddinggemma-2", "--local-dir"]).arg(&mdir).status();
        }
    }
    out.push(("embed-model", Some(mdir.display().to_string()).filter(|_| have(&mdir)), false, format!("{dl}; only dense `tfa onto search` needs it (exact search works without)")));
    out
}

fn dirs_home() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map(PathBuf::from)
}

// ------------------------------------------------------------------ setup
pub fn setup(remove: bool, dry_run: bool) -> Res<Outcome> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let exe_s = exe.display().to_string();
    let mut actions = vec![];
    // Claude Code
    if which("claude").is_some() {
        let args: Vec<String> = if remove { vec!["mcp".into(), "remove".into(), "--scope".into(), "user".into(), "tfa".into()] } else { vec!["mcp".into(), "add".into(), "--scope".into(), "user".into(), "tfa".into(), "--".into(), exe_s.clone(), "mcp".into()] };
        let mut done = None;
        if !dry_run {
            let o = std::process::Command::new(resolve_prog("claude")).args(&args).output().map_err(|e| e.to_string())?;
            done = Some(o.status.success());
        }
        actions.push(json!({"agent": "claude-code", "command": format!("claude {}", args.join(" ")), "ok": done}));
    } else {
        actions.push(json!({"agent": "claude-code", "skipped": "claude not on PATH"}));
    }
    // Codex: ~/.codex/config.toml
    if let Some(h) = dirs_home() {
        let cfg = h.join(".codex").join("config.toml");
        let cur = fs::read_to_string(&cfg).unwrap_or_default();
        let block = format!("\n[mcp_servers.tfa]\ncommand = {:?}\nargs = [\"mcp\"]\n", exe_s);
        let has = cur.contains("[mcp_servers.tfa]");
        let new = if remove {
            let mut out = String::new();
            let mut skip = false;
            for l in cur.lines() {
                if l.trim() == "[mcp_servers.tfa]" {
                    skip = true;
                    continue;
                }
                if skip && l.trim_start().starts_with('[') {
                    skip = false;
                }
                if !skip {
                    out.push_str(l);
                    out.push('\n');
                }
            }
            out
        } else if has {
            cur.clone()
        } else {
            format!("{cur}{block}")
        };
        if cfg.parent().is_some_and(|p| p.exists()) {
            if !dry_run && new != cur {
                let _ = fs::copy(&cfg, cfg.with_extension("toml.tfa-backup"));
                fs::write(&cfg, &new).map_err(|e| e.to_string())?;
            }
            actions.push(json!({"agent": "codex", "file": cfg, "change": if new == cur { "none" } else if remove { "remove [mcp_servers.tfa]" } else { "append [mcp_servers.tfa]" }, "backup": cfg.with_extension("toml.tfa-backup")}));
        } else {
            actions.push(json!({"agent": "codex", "skipped": "~/.codex not found"}));
        }
    }
    let text = actions.iter().map(|a| a.to_string()).collect::<Vec<_>>().join("\n") + if dry_run { "\n(dry run: nothing changed)" } else { "" };
    Ok(Outcome::info(json!({"actions": actions, "dry_run": dry_run, "remove": remove}), text))
}

// ------------------------------------------------------------------ profile / plan / explain
const HINTS: &[(&[&str], &str)] = &[
    (&["synchronize", ".item", "cpu()", "tolist", "numpy()", "cudaStreamSynchronize", "cudaMemcpy"], "host-sync"),
    (&["DataLoader", "__next__", "collate", "decode", "imread", "_worker", "queue.get"], "dataloader-stall"),
    (&["tokenize", "augment", "normalize", "resize", "transform"], "preprocessing-cost"),
    (&["save", "checkpoint", "log", "print", "write", "tensorboard", "wandb"], "postprocessing-cost"),
    (&["acquire", "lock", "wait", "join", "sleep"], "lock-contention"),
    (&["backward", "forward", "matmul", "conv", "linear", "mm", "einsum"], "compute-bound"),
    (&["step", "physics", "simulate", "integrate", "collide", "contact", "reset"], "python-overhead"),
    (&["copy", "to(", "cuda(", "pin_memory"], "pcie-transfer"),
];

pub fn classify(name: &str) -> &'static str {
    for (keys, b) in HINTS {
        if keys.iter().any(|k| name.contains(k)) {
            return b;
        }
    }
    "python-overhead"
}

pub fn pillars_for(root: &Path, bottleneck: &str) -> Vec<String> {
    let s = fs::read_to_string(root.join("ontology").join("PILLARS.yaml")).unwrap_or_default();
    let p: crate::model::Pillars = serde_yaml::from_str(&s).unwrap_or_default();
    let mut out = vec![];
    for pl in &p.pillars {
        for sec in &pl.sections {
            if sec.bottlenecks.iter().any(|b| b == bottleneck) && !out.contains(&pl.id) {
                out.push(pl.id.clone());
            }
        }
    }
    out
}

pub fn profile(project: &Path, cmd: &[String]) -> Res<Outcome> {
    if cmd.is_empty() {
        return err("give the command after --");
    }
    let is_py = cmd[0].contains("python") && cmd.get(1).is_some_and(|a| a.ends_with(".py"));
    let mut hot = vec![];
    let run = if is_py {
        let mut c = vec![cmd[0].clone(), "-m".into(), "cProfile".into(), "-s".into(), "tottime".into()];
        c.extend(cmd[1..].iter().cloned());
        benchx::run_timed(&c, project)?
    } else {
        benchx::run_timed(cmd, project)?
    };
    if !run.ok {
        return err(format!("command failed:\n{}", clip(&run.out, 1500)));
    }
    if is_py {
        let mut in_table = false;
        let mut total = 0.0;
        let mut rows = vec![];
        for l in run.out.lines() {
            if l.contains("tottime") && l.contains("filename:lineno") {
                in_table = true;
                continue;
            }
            if in_table {
                let f: Vec<&str> = l.split_whitespace().collect();
                if f.len() >= 6 {
                    if let (Ok(tt), Ok(ct)) = (f[1].parse::<f64>(), f[3].parse::<f64>()) {
                        let name = f[5..].join(" ");
                        total += tt;
                        rows.push((name, f[0].to_string(), tt, ct));
                    }
                }
            }
        }
        for (name, calls, tt, ct) in rows.into_iter().take(25) {
            let share = if total > 0.0 { tt / total } else { 0.0 };
            hot.push(json!({"function": name, "calls": calls, "self_s": tt, "total_s": ct, "self_share": share,
                "worth_it": share >= 0.02, "note": if share < 0.02 { "below 2%: time is in callees or I/O" } else { "" }, "bottleneck_guess": classify(&name)}));
        }
    }
    let text = if hot.is_empty() {
        format!("wall {:.3}s cpu {:?}s — no Python profile; for native/GPU code use perf / nsys / torch.profiler and feed the hot function names to `tfa plan --bottleneck`", run.wall, run.cpu)
    } else {
        let mut s = format!("wall {:.3}s cpu {:?}s; hottest by self time:\n", run.wall, run.cpu);
        for h in hot.iter().take(12) {
            s.push_str(&format!("  {:>5.1}% {:>9.3}s  {:<20} {}\n", 100.0 * h["self_share"].as_f64().unwrap_or(0.0), h["self_s"].as_f64().unwrap_or(0.0), h["bottleneck_guess"].as_str().unwrap_or(""), clip(h["function"].as_str().unwrap_or(""), 70)));
        }
        s
    };
    let data = json!({"command": cmd, "wall_s": run.wall, "cpu_s": run.cpu, "hotspots": hot, "provenance": benchx::provenance(project)});
    let _ = write_json(&tfa_dir(project).join("profile.json"), &data);
    Ok(Outcome::info(data, text))
}

pub fn plan(root: Option<&Path>, project: &Path, bottlenecks: Vec<String>, limit: usize) -> Res<Outcome> {
    let mut bs = bottlenecks;
    if bs.is_empty() {
        if let Ok(p) = read_json(&tfa_dir(project).join("profile.json")) {
            for h in p["hotspots"].as_array().into_iter().flatten().filter(|h| h["worth_it"] == json!(true)) {
                let b = h["bottleneck_guess"].as_str().unwrap_or("").to_string();
                if !bs.contains(&b) {
                    bs.push(b);
                }
            }
        }
    }
    if bs.is_empty() {
        return err("no bottleneck: pass --bottleneck <id> or run `tfa profile -- <cmd>` first");
    }
    let root = root.ok_or("ontology not found (pass --root to the training-fast-anything checkout)")?;
    let recs: Vec<crate::model::RepoRec> = crate::model::load_records(root).into_iter().filter_map(|l| l.rec.ok()).collect();
    let aggs = crate::aggregate::aggregate(&recs);
    let mut out = vec![];
    let mut text = String::new();
    for b in &bs {
        let mut list: Vec<_> = aggs.values().filter(|a| a.bottlenecks.contains(b)).collect();
        list.sort_by(|x, y| y.repo_count().cmp(&x.repo_count()));
        let pil = pillars_for(root, b);
        text.push_str(&format!("bottleneck `{b}` -> pillar {:?}\n", pil));
        let techs: Vec<J> = list
            .iter()
            .take(limit)
            .map(|a| {
                text.push_str(&format!("  - {} ({}) [{}] repos={}  -> tfa explain {}\n", a.id, a.name(), a.category(), a.repo_count(), a.id));
                json!({"id": a.id, "name": a.name(), "category": a.category(), "repos": a.repo_count()})
            })
            .collect();
        out.push(json!({"bottleneck": b, "pillars": pil, "techniques": techs}));
    }
    text.push_str("next: pick one technique per unit, `tfa init <unit>`, `tfa record <unit>`, implement, `tfa diff`, `tfa gate`, `tfa bench --unit`.\n");
    Ok(Outcome::info(json!({"plan": out}), text))
}

pub fn explain(root: &Path, id: &str) -> Res<Outcome> {
    let recs: Vec<crate::model::RepoRec> = crate::model::load_records(root).into_iter().filter_map(|l| l.rec.ok()).collect();
    let aggs = crate::aggregate::aggregate(&recs);
    let a = aggs.get(id).ok_or(format!("unknown technique `{id}` (tfa query --text ...)"))?;
    let mut uses = vec![];
    for u in a.uses.iter().take(4) {
        uses.push(json!({
            "repo": u.rec.repo,
            "effect": u.tech.effect.as_ref().map(crate::model::vs),
            "training_use": u.tech.training_use,
            "pitfalls": u.tech.pitfalls.iter().map(crate::model::vs).take(3).collect::<Vec<_>>(),
            "evidence": u.tech.evidence.iter().filter_map(|e| e.path.as_ref().map(|p| crate::model::blob_url(&u.rec.repo, &u.rec.commit, p))).take(2).collect::<Vec<_>>(),
        }));
    }
    let data = json!({"id": a.id, "name": a.name(), "category": a.category(), "bottlenecks": a.bottlenecks, "repos": a.repo_count(), "uses": uses});
    let text = clip(&serde_json::to_string_pretty(&data).unwrap(), 4000);
    Ok(Outcome::info(data, text))
}

// ------------------------------------------------------------------ check (CI)
pub fn check(project: &Path, units: Vec<String>, no_bench: bool, max_slowdown: f64) -> Res<Outcome> {
    let units = if units.is_empty() { unit::list_units(project) } else { units };
    let mut res = vec![];
    for n in &units {
        let u = unit::load_unit(project, n)?;
        let v = unit::diff_core(project, &u, &unit::DiffOpts::default())?;
        let h = unit::diff_core(project, &u, &unit::DiffOpts { held_out: true, ..Default::default() })?;
        let mut verdict = if v.ok && h.ok { "pass" } else { "output_mismatch" };
        let mut bench = J::Null;
        if verdict == "pass" && !no_bench {
            if let Some(b) = &u.bench {
                let r = benchx::ab_bench(project, &benchx::AbOpts { baseline: shell_split(&b.baseline), candidate: shell_split(&b.candidate), warmup: 1, metric_prefix: b.metric_prefix.clone(), higher_is_better: b.higher_is_better.unwrap_or(true), micro: false, speed: benchx::Speed { fixed: b.rounds, ..Default::default() } })?;
                let cq1 = r["paired_change_pct"]["q1"].as_f64().unwrap_or(0.0);
                let band = r["aa_band_pct"]["q3"].as_f64().unwrap_or(0.0).max(max_slowdown);
                let lower_better = !r["judged_on"].as_str().unwrap_or("").starts_with("metric") || !b.higher_is_better.unwrap_or(true);
                let regressed = if lower_better { cq1 > band } else { r["paired_change_pct"]["q3"].as_f64().unwrap_or(0.0) < -band };
                if regressed {
                    verdict = "regression";
                } else if r["verdict"] == "noise" || r["verdict"] == "inconclusive" {
                    verdict = "inconclusive";
                }
                bench = r;
            }
        }
        res.push(json!({"unit": n, "verdict": verdict, "visible_failed": v.data["failed"], "held_out_failed": h.data["failed"], "bench": bench}));
    }
    let bad = res.iter().any(|r| r["verdict"] == "output_mismatch" || r["verdict"] == "regression");
    let text = res.iter().map(|r| format!("{:<20} {}", r["unit"].as_str().unwrap_or(""), r["verdict"].as_str().unwrap_or(""))).collect::<Vec<_>>().join("\n");
    let data = json!({"units": res, "max_slowdown_pct": max_slowdown});
    let _ = write_json(&tfa_dir(project).join("check.json"), &data);
    audit(project, "check", None, if bad { "fail" } else { "pass" }, json!({"units": res.len()}));
    Ok(Outcome::new(if bad { "fail" } else { "pass" }, data, text))
}

// ------------------------------------------------------------------ go (agent loop)
pub struct GoOpts {
    pub unit: String,
    pub agent: String,
    pub attempts: usize,
    pub bench: bool,
    pub enable: bool,
}

fn write_task(project: &Path, u: &unit::Unit, last: Option<&J>) -> Res<PathBuf> {
    let p = unit::paths(project, &u.name);
    let cases = read_jsonl(&p.cases).unwrap_or_default();
    let mut s = format!("# TASK: optimize unit `{}`\n\n", u.name);
    s.push_str(&format!("Make `{}` produce the same outputs as `{}` (numerically equivalent under the stored tolerance), faster.\n\n", u.candidate, u.original));
    s.push_str(&format!("Edit only: {:?}\n\nRules:\n- Do not edit .tfa recordings, the tolerance, or the original sources {:?}.\n- Do not call the original or read recordings from the candidate.\n- Done means `tfa gate {}` passes (it also checks hidden held-out cases).\n", u.candidate_sources, u.sources, u.name));
    if let Ok(r) = fs::read_to_string(tfa_dir(project).join("RULES.md")) {
        s.push_str(&format!("\n## User rules (.tfa/RULES.md)\n{r}\n"));
    }
    s.push_str(&format!("\n## Tolerance\n{:?}\n\n## Example cases ({} visible)\n", u.tolerance, cases.len()));
    for c in cases.iter().take(3) {
        s.push_str(&format!("- input {}\n  output {}\n", clip(&c["input"].to_string(), 300), clip(&c["output"].to_string(), 300)));
    }
    if let Some(l) = last {
        s.push_str(&format!("\n## Last diff\n```\n{}\n```\n", clip(&serde_json::to_string_pretty(&l["groups"]).unwrap_or_default(), 3000)));
    }
    let tp = p.dir.join("TASK.md");
    fs::write(&tp, s).map_err(|e| e.to_string())?;
    Ok(tp)
}

pub fn go(project: &Path, o: GoOpts) -> Res<Outcome> {
    let u = unit::load_unit(project, &o.unit)?;
    if !unit::paths(project, &o.unit).fp.exists() {
        return err(format!("record first: tfa record {}", o.unit));
    }
    let mut history = vec![];
    let mut last: Option<J> = None;
    for attempt in 1..=o.attempts.max(1) {
        let task = write_task(project, &u, last.as_ref())?;
        let prompt = format!("Read {} and do the task in it. Use tfa diff {} to check your work. Stop when it passes.", task.display(), u.name);
        let (prog, args): (String, Vec<String>) = match o.agent.as_str() {
            "claude" => ("claude".into(), vec!["-p".into(), prompt.clone(), "--permission-mode".into(), "acceptEdits".into()]),
            "codex" => ("codex".into(), vec!["exec".into(), prompt.clone()]),
            other => {
                let mut w = shell_split(other);
                let p = w.remove(0);
                w.push(task.display().to_string());
                (p, w)
            }
        };
        let st = std::process::Command::new(resolve_prog(&prog)).args(&args).current_dir(project).env("TFA_TASK", &task).status().map_err(|e| format!("agent `{prog}`: {e}"))?;
        let d = unit::diff(project, &o.unit, unit::DiffOpts { show: 5, ..Default::default() })?;
        history.push(json!({"attempt": attempt, "agent_exit": st.code(), "diff": d.verdict, "failed": d.data["failed"]}));
        if d.verdict == "pass" {
            let g = unit::gate(project, &o.unit, Default::default())?;
            history.push(json!({"attempt": attempt, "gate": g.verdict}));
            if g.verdict == "pass" {
                let mut extra = String::new();
                if o.bench {
                    if let Some(b) = &u.bench {
                        let r = benchx::ab_bench(project, &benchx::AbOpts { baseline: shell_split(&b.baseline), candidate: shell_split(&b.candidate), warmup: 1, metric_prefix: b.metric_prefix.clone(), higher_is_better: b.higher_is_better.unwrap_or(true), micro: false, speed: benchx::Speed { fixed: b.rounds, ..Default::default() } })?;
                        extra = format!(" bench {} speedup {}", r["verdict"], r["speedup"]);
                        save_unit_bench(project, &u, &r)?;
                    }
                }
                if o.enable && u.enable.is_some() {
                    let e = unit::enable(project, &o.unit, false)?;
                    extra.push_str(&format!(" enable {}", e.verdict));
                }
                audit(project, "go", Some(&o.unit), "pass", json!({"attempts": attempt}));
                return Ok(Outcome::new("pass", json!({"unit": o.unit, "history": history}), format!("go {}: gate passed on attempt {attempt}{extra}", o.unit)));
            }
            last = Some(g.data.clone());
        } else {
            if d.data["trend"]["stalled"] == json!(true) {
                audit(project, "go", Some(&o.unit), "fail", json!({"stalled": true, "attempts": attempt}));
                return Ok(Outcome::new("fail", json!({"unit": o.unit, "history": history, "stalled": true, "fix": "no progress in 3 attempts: ask the user"}), format!("go {}: STALLED after {attempt} attempts — ask the user", o.unit)));
            }
            last = Some(d.data.clone());
        }
    }
    audit(project, "go", Some(&o.unit), "fail", json!({"attempts": o.attempts}));
    Ok(Outcome::new("fail", json!({"unit": o.unit, "history": history, "fix": "attempt limit reached; inspect TASK.md and the last diff"}), format!("go {}: no passing gate after {} attempts", o.unit, o.attempts)))
}

pub fn save_unit_bench(project: &Path, u: &unit::Unit, r: &J) -> Res {
    let m = unit::source_hashes(project, &u.candidate_sources);
    let sha = sha256(format!("{:?}|{}", m, u.candidate).as_bytes());
    write_json(&unit::paths(project, &u.name).dir.join("bench.json"), &json!({"ts": now(), "candidate_sha": sha, "result": r, "provenance": benchx::provenance(project)}))
}

// ------------------------------------------------------------------ port (delegation)
pub fn port(project: &Path, backend: &str, args: &[String]) -> Res<Outcome> {
    let prog = match backend {
        "rust-anything" | "fast-anything" => backend,
        _ => return err("--backend rust-anything | fast-anything"),
    };
    let Some(path) = which(prog) else {
        return Ok(Outcome::fail(&format!("{prog} is not installed"), if prog == "rust-anything" { "cargo install rust-anything" } else { "npm i -g @el4cteo/fast-anything" }));
    };
    let o = std::process::Command::new(path).args(args).current_dir(project).output().map_err(|e| e.to_string())?;
    let out = String::from_utf8_lossy(&o.stdout).to_string();
    let parsed: J = serde_json::from_str(out.trim()).unwrap_or(json!({"stdout": clip(&out, 20000)}));
    let rec = json!({"ts": now(), "backend": prog, "args": args, "exit": o.status.code(), "result": parsed, "stderr": clip(&String::from_utf8_lossy(&o.stderr), 4000)});
    let _ = write_json(&tfa_dir(project).join("delegated").join(format!("{prog}-{}.json", now())), &rec);
    audit(project, "port", None, if o.status.success() { "pass" } else { "fail" }, json!({"backend": prog, "args": args}));
    Ok(Outcome::new(if o.status.success() { "pass" } else { "fail" }, rec, format!("{prog} {} -> exit {:?}\n{}", args.join(" "), o.status.code(), clip(&out, 4000))))
}
