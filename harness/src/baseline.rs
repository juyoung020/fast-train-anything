use crate::native_cli::{BaselineArgs, Env};
use crate::result_types::{save, Speed};
use crate::spec_types::Spec;
use crate::util::Outcome;
use crate::util::{shell_split, which, Res};
use serde_json::{json, Value as J};
use std::path::{Path, PathBuf};
use std::process::Command;

fn exe(name: &str) -> String {
    if cfg!(windows) { format!("{name}.exe") } else { name.to_string() }
}

pub fn fta_prof_path(env: &Env, explicit: Option<&Path>) -> Res<PathBuf> {
    if let Some(p) = explicit {
        let p = env.path(p);
        return if p.exists() { Ok(p) } else { Err(format!("--fta-prof {}: not found", p.display())) };
    }
    if let Some(p) = std::env::var_os("FTA_PROF").map(PathBuf::from).filter(|p| p.exists()) {
        return Ok(p);
    }
    if let Some(p) = which("fta-prof") {
        return Ok(p);
    }
    let mut roots = vec![];
    if let Ok(r) = env.plugin_root() {
        roots.push(r);
    }
    roots.push(Path::new(env!("CARGO_MANIFEST_DIR")).join(".."));
    for r in roots {
        let p = r.join("dist").join(exe("fta-prof"));
        if p.exists() {
            return Ok(p);
        }
        let p = r.join("tools").join("target").join("release").join(exe("fta-prof"));
        if p.exists() {
            return Ok(p);
        }
    }
    Err("fta-prof not found (PATH, $FTA_PROF, <plugin>/tools/target/release)".into())
}

pub fn shim_dir(env: &Env) -> PathBuf {
    if let Ok(r) = env.plugin_root() {
        let d = r.join("harness").join("shim");
        if d.join("tfa_record.py").exists() {
            return d;
        }
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("shim")
}

pub fn python(explicit: Option<&str>) -> String {
    if let Some(p) = explicit {
        return p.to_string();
    }
    if which("python").is_some() { "python".into() } else { "python3".into() }
}

pub fn command(prog: &Path, py: &str) -> Command {
    if prog.extension().is_some_and(|e| e == "py") {
        let mut c = Command::new(crate::util::resolve_prog(py));
        c.arg(prog);
        c
    } else {
        Command::new(prog)
    }
}

fn tail(s: &[u8], n: usize) -> String {
    let t = String::from_utf8_lossy(s);
    let lines: Vec<&str> = t.lines().collect();
    lines[lines.len().saturating_sub(n)..].join("\n")
}

pub fn speed_from(summary: &J, env_per_step: u64, prof_dir: &str) -> Speed {
    let st = &summary["steps"];
    let m = &summary["measurement"];
    let per_s = st["per_s"].as_f64().filter(|v| *v > 0.0)
        .or_else(|| st["median_us"].as_f64().filter(|v| *v > 0.0).map(|u| 1e6 / u)).unwrap_or(0.0);
    let env_per_s = summary["env_per_s"].as_f64().filter(|v| *v > 0.0).unwrap_or(per_s * env_per_step as f64);
    Speed {
        steps_per_s: per_s,
        env_steps_per_s: env_per_s,
        step_median_us: if per_s > 0.0 { 1e6 / per_s } else { 0.0 },
        env_per_step,
        measure_steps: st["measured"].as_u64().or(st["count"].as_u64()).unwrap_or(0),
        confidence: m["confidence"].as_str().unwrap_or("low").into(),
        stop: m["stop"].as_str().unwrap_or("").into(),
        hold_s: m["hold_s"].as_f64().unwrap_or(0.0),
        prof_dir: prof_dir.into(),
        gpu_other_processes: summary["gpu_other_processes"].as_array().cloned().unwrap_or_default(),
    }
}

fn fail(what: &str, owner: &str, reproduce: &str, hint: &str, data: J) -> Outcome {
    let text = format!("FAIL baseline {what}\nowner: {owner}   reproduce: {reproduce}\nhint: {hint}");
    Outcome::new("fail", json!({"error": what, "owner": owner, "reproduce": reproduce, "hint": hint, "detail": data}), text)
}

pub fn run(env: &Env, a: &BaselineArgs) -> Res<Outcome> {
    let entry = shell_split(&a.entry);
    if entry.is_empty() {
        return Ok(Outcome::fail("empty --entry", "tfa baseline --entry \"python train.py ...\""));
    }
    if !crate::program::is_recordable(&entry) {
        return crate::program::baseline(env, a);
    }
    if let Some(cmd) = a.external_oracle.as_deref() {
        let o = external(env, a, cmd, &entry);
        let _ = crate::bootstrap::bootstrap(&env.project);
        return o;
    }
    let out = std::path::absolute(env.path(&a.out)).map_err(|e| e.to_string())?;
    let project = std::path::absolute(&env.project).map_err(|e| e.to_string())?;
    let truth = out.join("truth");
    std::fs::create_dir_all(&truth).map_err(|e| e.to_string())?;
    for stale in [truth.join("DONE"), out.join("steps.txt")] {
        let _ = std::fs::remove_file(stale);
    }
    let py = python(a.python.as_deref());
    let shim = std::path::absolute(shim_dir(env)).map_err(|e| e.to_string())?;
    let fp = match fta_prof_path(env, a.fta_prof.as_deref()) {
        Ok(p) => std::path::absolute(&p).unwrap_or(p),
        Err(e) => return Ok(Outcome::fail(&e, "cargo build --release --manifest-path tools/Cargo.toml -p fta-prof, or pass --fta-prof")),
    };
    let steps = out.join("steps.txt");
    let done = truth.join("DONE");
    let prof = out.join("prof");
    let mut c = command(&fp, &py);
    c.args(["--json", "run", "--out"]).arg(&prof).args(["--budget", &a.budget.to_string(), "--steps-file"]).arg(&steps)
        .arg("--hold-until").arg(&done).args(["--hold-budget", &a.hold_budget.to_string()]);
    if let Some(n) = a.env_per_step {
        c.args(["--env-per-step", &n.to_string()]);
    }
    c.arg("--").arg(&py).arg(shim.join("tfa_record.py")).arg("--out").arg(&out).args(["--k", &a.k.to_string(), "--steps-file"]).arg(&steps).arg("--");
    c.args(&entry).current_dir(&project);
    let reproduce = format!("tfa baseline --entry \"{}\"", a.entry);
    let o = c.output().map_err(|e| format!("{}: {e}", fp.display()))?;
    if !done.exists() {
        let log = std::fs::read_to_string(prof.join("target.log")).unwrap_or_default();
        return Ok(fail("record: truth/DONE never written", &a.entry, &reproduce,
            "the reference failed or never finished one training step; see .tfa/baseline/prof/target.log",
            json!({"fta_prof": tail(&o.stdout, 5), "stderr": tail(&o.stderr, 10), "target_log": log.lines().rev().take(10).collect::<Vec<_>>()})));
    }
    let spec = Spec::load(&out.join("spec.yaml"))?;
    let summary: J = std::fs::read_to_string(prof.join("summary.json")).ok().and_then(|t| serde_json::from_str(&t).ok())
        .or_else(|| String::from_utf8_lossy(&o.stdout).lines().rev().find_map(|l| serde_json::from_str(l).ok()))
        .unwrap_or(J::Null);
    let rel = |p: &Path| p.strip_prefix(&project).unwrap_or(p).display().to_string().replace('\\', "/");
    let eps = a.env_per_step.unwrap_or(spec.env_per_step);
    let speed = speed_from(&summary, eps, &rel(&prof));
    save(&out.join("speed.json"), &speed)?;
    let lowp = a.lowp.clone().unwrap_or_else(|| "auto".into());
    let r = Command::new(crate::util::resolve_prog(&py)).arg(shim.join("tfa_replay.py")).arg("--base").arg(&out)
        .args(["--check-rng", "--insensitive", "--lowp", &lowp, "--heldout-seeds", &a.heldout_seeds.to_string(), "--perturb-ulp", "1"])
        .current_dir(&project).output().map_err(|e| format!("tfa_replay.py: {e}"))?;
    let rep: J = String::from_utf8_lossy(&r.stdout).lines().rev().find_map(|l| serde_json::from_str(l).ok()).unwrap_or(J::Null);
    let seed = spec.seeds.first().copied().unwrap_or(0);
    let mut need: Vec<PathBuf> = vec![out.join("spec.yaml"), truth.join(format!("seed{seed}.safetensors")), out.join("truth_lowp").join(format!("seed{seed}.safetensors")),
        out.join("rng").join(format!("seed{seed}.safetensors")), out.join("speed.json"), out.join("horizon.json"), prof.join("summary.json"), truth.join("l3.safetensors")];
    for s in 1..=a.heldout_seeds as u64 {
        need.push(out.join("heldout").join(format!("seed{}.safetensors", seed + s)));
    }
    let missing: Vec<String> = need.iter().filter(|p| !p.exists()).map(|p| rel(p)).collect();
    let identical = rep["replay"]["identical"].as_bool();
    let data = json!({"out": rel(&out), "speed": speed, "spec": {"step_fns": spec.step_fns.len(), "rng_sites": spec.rng_sites.len(), "k": spec.k, "env_per_step": spec.env_per_step},
        "replay": rep, "missing": missing, "fta_prof": fp.display().to_string()});
    if !missing.is_empty() || identical == Some(false) || r.status.code() != Some(0) {
        let what = if !missing.is_empty() { format!("outputs missing: {}", missing.join(", ")) }
            else if identical == Some(false) { format!("replay with recorded RNG differs at {}", rep["replay"]["first_diff"]["name"]) }
            else { format!("replay errors: {}", rep["errors"]) };
        let hint = if identical == Some(false) { "an RNG source is not hooked (torch / python random / a Generator built outside numpy); see truth/replay.json" }
            else { "see .tfa/baseline/truth/*.json and the replay stderr in data.replay" };
        let mut f = fail(&what, &rel(&shim.join("tfa_replay.py")), &reproduce, hint, data);
        f.data["replay_stderr"] = json!(tail(&r.stderr, 12));
        return Ok(f);
    }
    let _ = crate::bootstrap::bootstrap(&env.project);
    let insens = rep["insensitive"]["insensitive_calls"].as_u64().unwrap_or(0);
    let text = format!(
        "baseline: {} env-steps/s ({:.1} steps/s x {} env/step), confidence {}, stop: {}\n\
         recorded k={} steps in {:.1} s: {} step fns, {} rng sites -> {}/spec.yaml\n\
         replays: rng identical, lowp {} (fp32_ok {}), heldout seeds {}, horizon h={}, {} insensitive calls flagged\n\
         -> {}/{{prof,truth,truth_lowp,heldout,rng,speed.json,horizon.json}}",
        format_num(speed.env_steps_per_s), speed.steps_per_s, eps, speed.confidence, speed.stop, spec.k, speed.hold_s, spec.step_fns.len(), spec.rng_sites.len(),
        rel(&out), lowp, rep["lowp"]["fp32_ok"], a.heldout_seeds, rep["horizon"]["h"], insens, rel(&out));
    Ok(Outcome::new("pass", data, text))
}

fn format_num(v: f64) -> String {
    if v >= 1e6 { format!("{:.2}M", v / 1e6) } else if v >= 1e3 { format!("{:.1}k", v / 1e3) } else { format!("{v:.1}") }
}

pub fn sh(cmd: &str, dir: &Path, envs: &[(&str, String)]) -> std::io::Result<std::process::Output> {
    let mut c = if cfg!(windows) { let mut c = Command::new("cmd"); c.arg("/C").arg(cmd); c } else { let mut c = Command::new("sh"); c.arg("-c").arg(cmd); c };
    for (k, v) in envs {
        c.env(k, v);
    }
    c.current_dir(dir).output()
}

fn external(env: &Env, a: &BaselineArgs, cmd: &str, entry: &[String]) -> Res<Outcome> {
    let out = std::path::absolute(env.path(&a.out)).map_err(|e| e.to_string())?;
    let project = std::path::absolute(&env.project).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let reproduce = format!("tfa baseline --entry \"{}\" --external-oracle \"{cmd}\"", a.entry);
    let o = sh(cmd, &project, &[]).map_err(|e| format!("oracle `{cmd}`: {e}"))?;
    let code = o.status.code();
    let oracle = json!({"cmd": cmd, "kind": "external", "registered": crate::util::now(), "reference_exit": code,
        "reference_tail": tail(&o.stdout, 5), "env": "FTA_NATIVE_RUN=<project>/native/run", "pass": "exit 0"});
    crate::util::write_json(&out.join("oracle.json"), &oracle)?;
    if code != Some(0) {
        return Ok(fail("external oracle fails on the reference itself", cmd, &reproduce, "the check must pass on the unmodified program before it can judge the new one", oracle));
    }
    let py = python(a.python.as_deref());
    let fp = match fta_prof_path(env, a.fta_prof.as_deref()) {
        Ok(p) => std::path::absolute(&p).unwrap_or(p),
        Err(e) => return Ok(Outcome::fail(&e, "cargo build --release --manifest-path tools/Cargo.toml -p fta-prof, or pass --fta-prof")),
    };
    let prof = out.join("prof");
    let mut c = command(&fp, &py);
    c.args(["--json", "run", "--out"]).arg(&prof).args(["--budget", &a.budget.to_string()]);
    if let Some(n) = a.env_per_step {
        c.args(["--env-per-step", &n.to_string()]);
    }
    c.arg("--").args(entry).current_dir(&project);
    let o = c.output().map_err(|e| format!("{}: {e}", fp.display()))?;
    let summary: J = std::fs::read_to_string(prof.join("summary.json")).ok().and_then(|t| serde_json::from_str(&t).ok())
        .or_else(|| String::from_utf8_lossy(&o.stdout).lines().rev().find_map(|l| serde_json::from_str(l).ok()))
        .unwrap_or(J::Null);
    let rel = |p: &Path| p.strip_prefix(&project).unwrap_or(p).display().to_string().replace('\\', "/");
    let speed = speed_from(&summary, a.env_per_step.unwrap_or(1), &rel(&prof));
    save(&out.join("speed.json"), &speed)?;
    let text = format!("baseline (external oracle): {} env-steps/s, confidence {}\noracle `{cmd}` passes on the reference -> {}/oracle.json\nnext: the planner writes native/SPEC.md and the contract from the reference (no spec.yaml recording)",
        format_num(speed.env_steps_per_s), speed.confidence, rel(&out));
    Ok(Outcome::new("pass", json!({"oracle": oracle, "speed": speed}), text))
}
