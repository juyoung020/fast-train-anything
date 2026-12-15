use crate::util::Outcome;
use crate::util::*;
use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};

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
    add("python", ver(py, &["--version"]), false, "needed for the recording shim (tfa baseline)");
    add("numpy", ver(py, &["-c", "import numpy;print('numpy',numpy.__version__)"]), false, "pip install numpy (shim tensor encoding)");
    add("torch", ver(py, &["-c", "import torch;print('torch',torch.__version__)"]), false, "needed for torch references");
    add("nvcc", ver("nvcc", &["--version"]), false, "CUDA toolkit, only for CUDA kernels");
    add("ncu", ver("ncu", &["--version"]), false, "Nsight Compute, for kernel metrics");
    add("nvidia-smi", ver("nvidia-smi", &["--query-gpu=name,driver_version", "--format=csv,noheader"]), false, "NVIDIA driver");
    add("claude", ver("claude", &["--version"]), false, "for `tfa go --agent claude` and `tfa setup`");
    add("codex", ver("codex", &["--version"]), false, "for `tfa go --agent codex`");
    let busy = which("nvidia-smi").and_then(|_| {
        let o = std::process::Command::new("nvidia-smi").args(["--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"]).output().ok()?;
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
    text.push_str(&format!("  MCP registered in Claude Code: {registered} (fix: install the fast-train-anything plugin, or `tfa setup`)\n  project .tfa: {}\n", project.join(".tfa").exists()));
    Outcome::new(if ok { "pass" } else { "fail" }, json!({"tools": items, "gpu_processes": busy, "claude_mcp_registered": registered, "project_tfa": project.join(".tfa").exists()}), text)
}

fn reg_dword(key: &str, value: &str) -> Option<u32> {
    if !cfg!(windows) {
        return None;
    }
    let o = std::process::Command::new("reg").args(["query", key, "/v", value]).output().ok()?;
    let s = String::from_utf8_lossy(&o.stdout);
    let hex = s.lines().find(|l| l.contains("REG_DWORD"))?.split_whitespace().last()?.trim_start_matches("0x").to_string();
    u32::from_str_radix(&hex, 16).ok()
}

fn system_checks(fix: bool) -> Vec<(&'static str, Option<String>, bool, String)> {
    let mut out = vec![];
    let cuda = std::env::var_os("CUDA_PATH").map(PathBuf::from).filter(|p| p.join("include").join("cuda.h").exists());
    out.push(("CUDA_PATH", cuda.map(|p| p.display().to_string()), false, "install the CUDA toolkit (https://developer.nvidia.com/cuda-downloads) and set CUDA_PATH; without it kernels and fta-embed build CPU-only".to_string()));

    let counters = if cfg!(windows) {
        match reg_dword(r"HKLM\SYSTEM\CurrentControlSet\Services\nvlddmkm\Global\NVTweak", "RmProfilingAdminOnly") {
            Some(0) => Some("RmProfilingAdminOnly=0 (on R610+ drivers also allow it in the NVIDIA App; deep mode reports ERR_NVGPUCTRPERM if not)".to_string()),
            _ => None,
        }
    } else {
        let p = fs::read_to_string("/proc/driver/nvidia/params").unwrap_or_default();
        p.lines().find(|l| l.starts_with("RmProfilingAdminOnly")).filter(|l| l.trim_end().ends_with(": 0")).map(|_| "all users (RmProfilingAdminOnly: 0)".to_string())
    };
    let counters_fix = if cfg!(windows) {
        r#"driver R610+: NVIDIA App (as admin) > System > Advanced > Developer > Manage GPU Performance Counters > allow all users (the Control Panel page is gone from R610, and RmProfilingAdminOnly=0 alone no longer grants access there); older drivers: NVIDIA Control Panel > Desktop > Enable Developer Settings > Manage GPU Performance Counters > "Allow access to all users", or (admin) reg add "HKLM\SYSTEM\CurrentControlSet\Services\nvlddmkm\Global\NVTweak" /v RmProfilingAdminOnly /t REG_DWORD /d 0 /f, then reboot. Real check: `fta-prof run --mode deep` reports ERR_NVGPUCTRPERM when still blocked"#
    } else {
        "echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-prof.conf, rebuild initramfs, reboot"
    };
    out.push(("gpu-counters", counters, false, format!("{counters_fix} (needed for fta-prof deep/metrics mode; trace mode works without)")));
    if cfg!(windows) {
        let key = r"HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers";
        let v = reg_dword(key, "TdrDelay");
        out.push(("TdrDelay", v.filter(|&d| d >= 10).map(|d| format!("{d} s")), false, format!(r#"currently {} — (admin) reg add "{key}" /v TdrDelay /t REG_DWORD /d 60 /f, then reboot; the 2 s default can reset the driver during kernel replay"#, v.map(|d| format!("{d} s")).unwrap_or_else(|| "unset (2 s default)".into()))));
    }
    let dir = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)).unwrap_or_default();
    let lib = |n: &str| if cfg!(windows) { format!("{n}.dll") } else { format!("lib{n}.so") };
    let env = crate::native_cli::Env { project: PathBuf::from("."), root: None, json: false };
    let prof = crate::baseline::fta_prof_path(&env, None).ok();
    out.push(("fta-prof", prof.as_ref().map(|p| p.display().to_string()), true, "bash <plugin>/scripts/install.sh (prebuilt release, else cargo build)".to_string()));
    let pdir = prof.as_ref().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or(dir);
    for n in ["fta_gpu_trace", "fta_gpu_metrics_inject", "fta_sanitizer"] {
        let f = pdir.join(lib(n));
        let name: &'static str = Box::leak(lib(n).into_boxed_str());
        out.push((name, Some(f.display().to_string()).filter(|_| f.exists()), false, "bash <plugin>/scripts/install.sh (GPU timeline / metrics / sanitizer injection)".to_string()));
    }
    let mdir = fta_embed::default_model_dir();
    let have = |d: &Path| d.join("model.safetensors").exists() && d.join("tokenizer.json").exists();
    let dl = format!("hf download google/embeddinggemma-2 --local-dir \"{}\" (accept the Gemma license on huggingface.co and `hf auth login` first; or set TFA_EMBED_MODEL)", mdir.display());
    let mut fail = String::new();
    if fix && !have(&mdir) {
        let hf = ["hf", "huggingface-cli"].into_iter().find(|p| which(p).is_some());
        match hf {
            Some(hf) => match std::process::Command::new(resolve_prog(hf)).args(["download", "google/embeddinggemma-2", "--local-dir"]).arg(&mdir).output() {
                Ok(o) if !o.status.success() => {
                    let e = String::from_utf8_lossy(&o.stderr);
                    let tail: Vec<&str> = e.lines().filter(|l| !l.trim().is_empty()).rev().take(3).collect();
                    fail = format!(" [--fix: `{hf} download` failed ({}): {}]", o.status, tail.into_iter().rev().collect::<Vec<_>>().join(" | "));
                }
                Err(e) => fail = format!(" [--fix: cannot run {hf}: {e}]"),
                _ => {}
            },
            None => fail = " [--fix: neither `hf` nor `huggingface-cli` on PATH: pip install -U huggingface_hub]".into(),
        }
    }
    out.push(("embed-model", Some(mdir.display().to_string()).filter(|_| have(&mdir)), false, format!("{dl}; only dense `tfa onto search` needs it (without it search falls back to lexical){fail}")));
    out
}

fn dirs_home() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map(PathBuf::from)
}

pub fn setup(remove: bool, dry_run: bool) -> Res<Outcome> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let exe_s = exe.display().to_string();
    let mut actions = vec![];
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

pub fn technique_briefs(root: &Path, ids: &std::collections::BTreeSet<String>) -> std::collections::BTreeMap<String, String> {
    if ids.is_empty() {
        return Default::default();
    }
    let recs: Vec<crate::model::RepoRec> = crate::model::load_records(root).into_iter().filter_map(|l| l.rec.ok()).collect();
    let aggs = crate::aggregate::aggregate(&recs);
    ids.iter().filter_map(|id| {
        let a = aggs.get(id)?;
        let u = a.uses.first();
        let used = u.and_then(|u| u.tech.training_use.clone()).map(|t| format!(" Use: {}.", clip(t.trim_end_matches('.'), 220))).unwrap_or_default();
        let pit = u.and_then(|u| u.tech.pitfalls.first()).map(|p| format!(" Pitfall: {}.", clip(crate::model::vs(p).trim_end_matches('.'), 160))).unwrap_or_default();
        let code = u.and_then(|u| u.tech.evidence.iter().find_map(|e| e.path.as_ref().map(|p| crate::model::blob_url(&u.rec.repo, &u.rec.commit, p)))).map(|c| format!(" Code: {c}")).unwrap_or_default();
        Some((id.clone(), format!("{id}: {}.{used}{pit}{code}", a.name().trim_end_matches('.'))))
    }).collect()
}

pub fn explain(root: &Path, id: &str) -> Res<Outcome> {
    let recs: Vec<crate::model::RepoRec> = crate::model::load_records(root).into_iter().filter_map(|l| l.rec.ok()).collect();
    let aggs = crate::aggregate::aggregate(&recs);
    let a = aggs.get(id).ok_or(format!("unknown technique `{id}` (tfa onto search <text>)"))?;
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
