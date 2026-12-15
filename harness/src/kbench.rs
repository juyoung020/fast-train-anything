use crate::native_cli::{paths, Env, VerifyArgs};
use crate::util::Outcome;
use crate::util::Res;
use clap::{Args, Parser};
use serde_json::{json, Value as J};
use std::path::{Path, PathBuf};

#[derive(Args, Debug, Clone)]
#[command(about = "`tfa kbench <kernel>` - one kernel of the native program on its recorded L1 cases: CUDA events, L2 flush between iterations, median us of each case averaged over the cases, achieved GB/s and GFLOP/s, ratio to its design bound in .tfa/sol.json")]
pub struct KbenchArgs {
    pub kernel: String,
    #[arg(long, default_value_t = 4)]
    pub cases: usize,
    #[arg(long, default_value_t = 20)]
    pub iters: u64,
    #[arg(help = "native binary (default: native/run.cmd on Windows, else native/run)")]
    #[arg(long)]
    pub run: Option<PathBuf>,
    #[arg(long, default_value = ".tfa/kbench/in")]
    pub in_dir: PathBuf,
    #[arg(long, default_value = paths::SOL)]
    pub sol: PathBuf,
    #[arg(long, default_value = ".tfa/kbench.json")]
    pub out: PathBuf,
}

pub fn gpu_skip_reason() -> Option<String> {
    if std::env::var("FTA_NO_CUDA").map(|v| v == "1").unwrap_or(false) {
        return Some("FTA_NO_CUDA=1".into());
    }
    match std::process::Command::new("nvidia-smi").arg("-L").output() {
        Ok(o) if o.status.success() && String::from_utf8_lossy(&o.stdout).contains("GPU") => None,
        _ => Some("no GPU (nvidia-smi -L found none)".into()),
    }
}

pub fn skipped(tool: &str, why: &str) -> Outcome {
    Outcome::new("skipped", json!({"tool": tool, "skipped": why}), format!("{tool}: SKIPPED ({why})"))
}

pub fn native_bin(env: &Env, run: &Option<PathBuf>) -> PathBuf {
    if let Some(r) = run {
        return env.path(r);
    }
    let exe = env.path(paths::NATIVE).join("target/release").join(format!("fta-app{}", std::env::consts::EXE_SUFFIX));
    if exe.exists() {
        return exe;
    }
    let cmd = env.path(paths::RUN).with_extension("cmd");
    if cfg!(windows) && cmd.exists() {
        return cmd;
    }
    env.path(paths::RUN)
}

pub struct NativeRun {
    pub ok: bool,
    pub stdout: String,
    pub stderr: String,
}

pub fn run_native(env: &Env, bin: &Path, args: &[String], envs: &[(&str, String)], timeout_s: f64) -> Res<NativeRun> {
    let s = format!("\"{}\"", bin.display());
    let mut c = crate::util::command_from(&s, &env.project)?;
    c.args(args).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped());
    for (k, v) in envs {
        c.env(k, v);
    }
    let _gpu = crate::util::gpu_lock();
    c.env("FTA_GPU_LOCK_HELD", "1");
    let ch = c.spawn().map_err(|e| format!("cannot start {s}: {e}"))?;
    let pid = ch.id();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(ch.wait_with_output());
    });
    let o = match rx.recv_timeout(std::time::Duration::from_secs_f64(timeout_s)) {
        Ok(r) => r.map_err(|e| e.to_string())?,
        Err(_) => {
            let _ = if cfg!(windows) {
                std::process::Command::new("taskkill").args(["/F", "/T", "/PID", &pid.to_string()]).output()
            } else {
                std::process::Command::new("kill").args(["-9", &pid.to_string()]).output()
            };
            return Err(format!("{s} {} exceeded {timeout_s} s", args.join(" ")));
        }
    };
    Ok(NativeRun { ok: o.status.success(), stdout: String::from_utf8_lossy(&o.stdout).into(), stderr: String::from_utf8_lossy(&o.stderr).into() })
}

pub fn tagged_json(text: &str, tag: &str) -> Option<J> {
    text.lines().filter_map(|l| l.trim().strip_prefix(tag)).find_map(|r| serde_json::from_str(r.trim()).ok())
}

#[derive(Parser)]
struct VerifyWrap {
    #[command(flatten)]
    v: VerifyArgs,
}

pub fn verify_args(argv: &[&str]) -> Res<VerifyArgs> {
    let mut a = vec!["verify"];
    a.extend_from_slice(argv);
    VerifyWrap::try_parse_from(a).map(|w| w.v).map_err(|e| e.to_string())
}

pub fn stage_cases(env: &Env, in_dir: &Path, layers: &str, extra: &[String]) -> Res<usize> {
    let d = in_dir.to_string_lossy().to_string();
    let mut argv: Vec<&str> = vec!["--stage", "--layers", layers, "--in-dir", &d];
    argv.extend(extra.iter().map(|s| s.as_str()));
    let a = verify_args(&argv)?;
    let r = crate::verify::verify(env, &a, false)?;
    if r.report.verdict != "staged" {
        return Err(r.text);
    }
    let staged: crate::result_types::StagedCases = crate::result_types::load(&env.path(in_dir).join("cases.json"))?;
    Ok(staged.cases.len())
}

pub fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

pub fn sol_kernel(sol: &J, kernel: &str) -> Option<J> {
    sol["kernels"].as_array()?.iter().find(|k| k["kernel"] == kernel).cloned()
}

pub fn summarize(us: &[f64], bound: Option<&J>) -> J {
    summarize_cases(us, 1, bound)
}

pub fn summarize_cases(us: &[f64], cases: usize, bound: Option<&J>) -> J {
    let n = if cases > 1 && us.len() % cases == 0 { cases } else { 1 };
    let per_case: Vec<f64> = us.chunks(us.len().div_ceil(n).max(1)).map(median).collect();
    let med = if n > 1 { per_case.iter().sum::<f64>() / n as f64 } else { median(us) };
    let min = us.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = us.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut o = json!({"samples": us.len(), "median_us": med, "min_us": min, "max_us": max});
    if n > 1 {
        o["case_median_us"] = json!(per_case);
    }
    if let Some(b) = bound {
        let l = b["launches_per_step"].as_f64().filter(|l| *l > 0.0).unwrap_or(1.0);
        let bytes = b["bytes"].as_f64().unwrap_or(0.0) / l;
        let flops = b["flops"].as_f64().unwrap_or(0.0) / l;
        let bus = b["min_time_us"].as_f64().unwrap_or(0.0) / l;
        let s = med * 1e-6;
        o["bytes"] = json!(bytes);
        o["flops"] = json!(flops);
        o["achieved_gbs"] = json!(if s > 0.0 { bytes / s / 1e9 } else { 0.0 });
        o["achieved_gflops"] = json!(if s > 0.0 { flops / s / 1e9 } else { 0.0 });
        o["bound"] = b["bound"].clone();
        o["bound_us"] = json!(bus);
        o["launches_per_step"] = json!(l);
        o["ratio_vs_bound"] = json!(if bus > 0.0 { med / bus } else { f64::NAN });
        o["pct_of_bound"] = json!(if med > 0.0 { bus / med * 100.0 } else { f64::NAN });
    }
    o
}

pub fn run(env: &Env, a: &KbenchArgs) -> Res<Outcome> {
    if let Some(why) = gpu_skip_reason() {
        return Ok(skipped("kbench", &why));
    }
    let t0 = std::time::Instant::now();
    let mut notes: Vec<String> = vec![];
    let in_dir = env.path(&a.in_dir);
    let module = crate::contract_types::Contract::load(&env.path(paths::CONTRACT)).ok().and_then(|c| c.kernels.iter().find(|k| k.name == a.kernel).map(|k| k.module.clone()));
    let extra: Vec<String> = module.map(|m| vec!["--module".to_string(), m]).unwrap_or_default();
    let staged = match stage_cases(env, &a.in_dir, "L1", &extra) {
        Ok(n) => Some(n),
        Err(e) => {
            notes.push(format!("no recorded L1 cases staged ({}) -> timed from init_state", crate::util::clip(&e, 160)));
            None
        }
    };
    let bin = native_bin(env, &a.run);
    let args = vec!["--fta-kbench".to_string(), a.kernel.clone(), "--iters".into(), a.iters.to_string(), "--cases".into(), a.cases.to_string()];
    let mut envs: Vec<(&str, String)> = vec![];
    if staged.is_some() {
        envs.push(("FTA_VERIFY_IN", in_dir.to_string_lossy().to_string()));
    }
    let r = run_native(env, &bin, &args, &envs, 600.0)?;
    let Some(raw) = tagged_json(&r.stdout, "FTA_KBENCH") else {
        return Ok(Outcome::fail(&format!("{} --fta-kbench {} gave no FTA_KBENCH line: {}", bin.display(), a.kernel, crate::util::clip(r.stderr.trim(), 400)), "regenerate the native program (tfa native new) so its runner has --fta-kbench, and check the kernel name"));
    };
    let us: Vec<f64> = raw["us"].as_array().map(|v| v.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default();
    let sol: J = std::fs::read_to_string(env.path(&a.sol)).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(J::Null);
    let bound = sol_kernel(&sol, &a.kernel);
    if bound.is_none() {
        notes.push(format!("{} has no row for {} -> no bound ratio (run tfa sol)", a.sol.display(), a.kernel));
    }
    let n_cases = raw["cases"].as_array().map(|c| c.len()).unwrap_or(1);
    let mut s = summarize_cases(&us, n_cases, bound.as_ref());
    s["kernel"] = json!(a.kernel);
    s["source"] = raw["source"].clone();
    s["cases"] = raw["cases"].clone();
    s["iters"] = raw["iters"].clone();
    s["l2_flush_bytes"] = raw["l2_flush_bytes"].clone();
    s["wall_s"] = json!(t0.elapsed().as_secs_f64());
    s["notes"] = json!(notes);
    let out = env.path(&a.out);
    if let Some(d) = out.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    std::fs::write(&out, serde_json::to_string_pretty(&s).unwrap_or_default()).map_err(|e| e.to_string())?;
    let mut t = format!("kbench {}: median {:.2} us over {} samples ({}; mean of each case's median when there are several cases)", a.kernel, s["median_us"].as_f64().unwrap_or(f64::NAN), us.len(), s["source"].as_str().unwrap_or(""));
    if bound.is_some() {
        t += &format!(
            "\n  {:.1} GB/s  {:.1} GFLOP/s  bound {:.2} us ({})  ratio {:.2}x of bound ({:.0}% of bound)",
            s["achieved_gbs"].as_f64().unwrap_or(0.0),
            s["achieved_gflops"].as_f64().unwrap_or(0.0),
            s["bound_us"].as_f64().unwrap_or(0.0),
            s["bound"].as_str().unwrap_or(""),
            s["ratio_vs_bound"].as_f64().unwrap_or(f64::NAN),
            s["pct_of_bound"].as_f64().unwrap_or(f64::NAN)
        );
    }
    for n in &notes {
        t += &format!("\n  note: {n}");
    }
    t += &format!("\n  details: {}", a.out.display());
    let v = if us.is_empty() { "fail" } else { "info" };
    Ok(Outcome::new(v, s, t))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_is_robust_to_one_cold_outlier() {
        let us = [10.0, 10.2, 9.8, 500.0, 10.1];
        assert!((median(&us) - 10.1).abs() < 1e-12);
        assert!((median(&[1.0, 3.0]) - 2.0).abs() < 1e-12);
        assert!(median(&[]).is_nan());
    }

    #[test]
    fn achieved_rates_and_bound_ratio_from_synthetic_timings() {
        let bound = json!({"kernel": "k", "bytes": 4.0e6, "flops": 2.0e6, "min_time_us": 5.0, "bound": "memory"});
        let us = [9.0, 10.0, 11.0, 10.0, 1000.0];
        let s = summarize(&us, Some(&bound));
        assert_eq!(s["median_us"], 10.0);
        assert!((s["achieved_gbs"].as_f64().unwrap() - 400.0).abs() < 1e-9);
        assert!((s["achieved_gflops"].as_f64().unwrap() - 200.0).abs() < 1e-9);
        assert!((s["ratio_vs_bound"].as_f64().unwrap() - 2.0).abs() < 1e-12);
        assert!((s["pct_of_bound"].as_f64().unwrap() - 50.0).abs() < 1e-9);
        assert_eq!(s["max_us"], 1000.0);
    }

    #[test]
    fn mixed_cases_average_their_own_medians() {
        let us = [100.0, 101.0, 100.0, 200.0, 201.0, 200.0, 300.0, 300.0, 302.0];
        let s = summarize_cases(&us, 3, None);
        assert!((s["median_us"].as_f64().unwrap() - 200.0).abs() < 1e-9);
        assert_eq!(s["case_median_us"], json!([100.0, 200.0, 300.0]));
        let moved = summarize_cases(&[100.0, 101.0, 100.0, 203.0, 204.0, 203.0, 300.0, 300.0, 302.0], 3, None);
        assert!((moved["median_us"].as_f64().unwrap() - 201.0).abs() < 1e-9);
    }

    #[test]
    fn parses_runner_line_and_sol_row() {
        let out = "noise\nFTA_KBENCH {\"kernel\":\"gae\",\"source\":\"l1\",\"cases\":[\"gae_t0\"],\"iters\":3,\"l2_flush_bytes\":134217728,\"us\":[1.5,2.5,2.0]}\n";
        let j = tagged_json(out, "FTA_KBENCH").unwrap();
        assert_eq!(j["kernel"], "gae");
        let sol = json!({"kernels": [{"kernel": "sim_step", "bytes": 1.0}, {"kernel": "gae", "bytes": 2.0, "min_time_us": 1.0}]});
        assert_eq!(sol_kernel(&sol, "gae").unwrap()["bytes"], 2.0);
        assert!(sol_kernel(&sol, "nope").is_none());
    }

    #[test]
    fn skip_without_cuda() {
        std::env::set_var("FTA_NO_CUDA", "1");
        assert_eq!(gpu_skip_reason().as_deref(), Some("FTA_NO_CUDA=1"));
        let env = Env { project: std::env::temp_dir(), root: None, json: true };
        let a = KbenchArgs { kernel: "k".into(), cases: 1, iters: 1, run: None, in_dir: "x".into(), sol: "s".into(), out: "o".into() };
        assert_eq!(run(&env, &a).unwrap().verdict, "skipped");
        std::env::remove_var("FTA_NO_CUDA");
    }
}
