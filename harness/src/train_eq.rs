use crate::contract_types::{Contract, FlagClass};
use crate::native_cli::{paths, Env, TrainEqArgs};
use crate::result_types::{self as rt, EqSide, TrainEq};
use crate::spec_types::Spec;
use crate::util::Outcome;
use crate::util::Res;
use serde_json::Value as J;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Row {
    pub samples: Option<f64>,
    pub wall: Option<f64>,
    pub value: f64,
}

const SAMPLE_COLS: &[&str] = &["samples", "env_steps", "global_step", "step"];
const WALL_COLS: &[&str] = &["wall_s", "wall", "time", "wall time", "wall_time"];

fn find_col(h: &[String], names: &[&str]) -> Option<usize> {
    names.iter().find_map(|n| h.iter().position(|c| c.trim().eq_ignore_ascii_case(n)))
}

pub fn parse_log(text: &str, metric: &str) -> Vec<Row> {
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let mut rows = vec![];
    if lines.iter().any(|l| l.starts_with('{')) {
        for l in lines.iter().filter(|l| l.starts_with('{')) {
            if let Ok(v) = serde_json::from_str::<J>(l) {
                let num = |k: &str| v.get(k).and_then(J::as_f64);
                if let Some(x) = num(metric).or_else(|| num("value")) {
                    rows.push(Row { samples: SAMPLE_COLS.iter().find_map(|k| num(k)), wall: WALL_COLS.iter().find_map(|k| num(k)), value: x });
                }
            }
        }
    } else if let Some(first) = lines.first() {
        let delim = if first.contains('\t') { '\t' } else { ',' };
        let head: Vec<String> = first.split(delim).map(|s| s.trim().trim_matches('"').to_string()).collect();
        let mcol = find_col(&head, &[metric]).or_else(|| find_col(&head, &["value"]));
        if let (Some(mc), true) = (mcol, head.len() > 1) {
            let (sc, wc) = (find_col(&head, SAMPLE_COLS), find_col(&head, WALL_COLS));
            for l in &lines[1..] {
                let f: Vec<&str> = l.split(delim).map(|s| s.trim().trim_matches('"')).collect();
                let num = |c: Option<usize>| c.and_then(|c| f.get(c)).and_then(|s| s.parse::<f64>().ok());
                if let Some(x) = num(Some(mc)) {
                    rows.push(Row { samples: num(sc), wall: num(wc), value: x });
                }
            }
        } else {
            let num_re = |k: &str| regex::Regex::new(&format!(r"(?:^|[\s,;]){}\s*[=:]\s*(-?[0-9.]+(?:[eE][-+]?[0-9]+)?)", regex::escape(k))).unwrap();
            let (re, sre, wre): (_, Vec<_>, Vec<_>) = (num_re(metric), SAMPLE_COLS.iter().map(|k| num_re(k)).collect(), WALL_COLS.iter().map(|k| num_re(k)).collect());
            let grab = |res: &[regex::Regex], l: &str| res.iter().find_map(|r| r.captures(l).and_then(|c| c[1].parse::<f64>().ok()));
            for l in &lines {
                if let Some(c) = re.captures(l) {
                    if let Ok(x) = c[1].parse() {
                        rows.push(Row { samples: grab(&sre, l), wall: grab(&wre, l), value: x });
                    }
                }
            }
        }
    }
    if let Some(w0) = rows.first().and_then(|r| r.wall) {
        if w0 > 1e8 {
            for r in &mut rows {
                r.wall = r.wall.map(|w| w - w0);
            }
        }
    }
    rows
}

pub fn final_metric(rows: &[Row]) -> Option<f64> {
    if rows.is_empty() {
        return None;
    }
    let n = (rows.len() / 10).max(1);
    Some(rows[rows.len() - n..].iter().map(|r| r.value).sum::<f64>() / n as f64)
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

pub fn noninferior(native: &[f64], reference: &[f64], delta: f64) -> bool {
    if native.is_empty() || reference.is_empty() {
        return false;
    }
    let r = mean(reference);
    mean(native) >= r - delta * r.abs()
}

pub fn metric_at_wall(rows: &[Row], t: f64) -> Option<f64> {
    rows.iter().filter(|r| r.wall.map(|w| w <= t).unwrap_or(false)).last().map(|r| r.value)
}

fn subst(cmd: &str, seed: u64, samples: u64, env_per_step: u64, log: &Path) -> String {
    let l = log.display().to_string();
    let l = if l.contains(' ') { format!("\"{l}\"") } else { l };
    cmd.replace("{seed}", &seed.to_string())
        .replace("{samples}", &samples.to_string())
        .replace("{steps}", &samples.div_ceil(env_per_step.max(1)).to_string())
        .replace("{log}", &l)
}

fn low_priority(c: &mut std::process::Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0000_4000);
    }
    #[cfg(not(windows))]
    {
        let _ = c;
    }
}

struct RunOut {
    rows: Vec<Row>,
    wall: f64,
}

fn reported_train_s(stdout: &str) -> Option<f64> {
    let re = regex::Regex::new(r"fta-train: .* in ([0-9.]+) ms").ok()?;
    re.captures(stdout).and_then(|c| c[1].parse::<f64>().ok()).map(|ms| ms / 1e3)
}

fn run_one(env: &Env, cmd: &str, log: &Path, low: bool, extra_env: &[(String, String)], metric: &str) -> Res<RunOut> {
    if let Some(d) = log.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    let _ = std::fs::remove_file(log);
    let cmd = if low && cfg!(unix) && crate::util::which("nice").is_some() { format!("nice -n 19 {cmd}") } else { cmd.to_string() };
    let mut c = crate::util::command_from(&cmd, &env.project)?;
    if low {
        low_priority(&mut c);
    }
    for (k, v) in extra_env {
        c.env(k, v);
    }
    let t0 = Instant::now();
    let o = c.output().map_err(|e| format!("cannot start `{cmd}`: {e}"))?;
    let stdout = String::from_utf8_lossy(&o.stdout).to_string();
    let wall = reported_train_s(&stdout).unwrap_or_else(|| t0.elapsed().as_secs_f64());
    if !o.status.success() {
        return Err(format!("`{cmd}` failed ({:?}): {}", o.status.code(), crate::util::clip(String::from_utf8_lossy(&o.stderr).trim(), 300)));
    }
    let text = std::fs::read_to_string(log).unwrap_or(stdout);
    let rows = parse_log(&text, metric);
    if rows.is_empty() {
        return Err(format!("no `{metric}` values in the log of `{cmd}` ({})", log.display()));
    }
    Ok(RunOut { rows, wall })
}

fn reference_files(dir: &Path) -> Res<Vec<PathBuf>> {
    if dir.is_file() {
        return Ok(vec![dir.to_path_buf()]);
    }
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
    v.sort();
    Ok(v)
}

fn save(env: &Env, a: &TrainEqArgs, r: &TrainEq) -> Res {
    rt::save(&env.path(&a.out), r)
}

pub fn run(env: &Env, a: &TrainEqArgs) -> Res<Outcome> {
    let spec = Spec::load(&env.path(&a.spec)).ok();
    let mut samples = a.samples.or_else(|| spec.as_ref().map(|s| s.k.max(1) * s.env_per_step.max(1))).unwrap_or(0);
    let mut res = TrainEq { verdict: "pending".into(), metric: a.metric.clone(), delta: a.delta, seeds: a.seeds, samples, ..Default::default() };
    let wait_for = env.path(&a.wait_for);

    if a.background {
        res.verdict = "running".into();
        res.job = Some("train-eq".into());
        save(env, a, &res)?;
        let mut args: Vec<String> = vec!["--project".into(), env.project.display().to_string(), "train-eq".into(), "--native-cmd".into(), a.native_cmd.clone()];
        if let Some(r) = &a.reference_cmd {
            args.extend(["--reference-cmd".into(), r.clone()]);
        }
        if let Some(r) = &a.reference_logs {
            args.extend(["--reference-logs".into(), env.path(r).display().to_string()]);
        }
        args.extend(["--seeds".into(), a.seeds.to_string(), "--metric".into(), a.metric.clone(), "--delta".into(), a.delta.to_string()]);
        if let Some(s) = a.samples {
            args.extend(["--samples".into(), s.to_string()]);
        }
        args.extend(["--spec".into(), a.spec.display().to_string(), "--wait-for".into(), a.wait_for.display().to_string(), "--out".into(), a.out.display().to_string()]);
        std::env::set_var("FTA_TRAIN_EQ_WAIT", "1");
        let o = crate::jobs::start_self(&env.project, "train-eq", &args, None)?;
        return Ok(Outcome::new("info", o.data, format!("train-eq started in the background (waits for {})\npoll: tfa job status train-eq; result: {}", a.wait_for.display(), a.out.display())));
    }

    if !wait_for.exists() {
        if std::env::var("FTA_TRAIN_EQ_WAIT").is_ok() {
            let t0 = Instant::now();
            while !wait_for.exists() {
                if t0.elapsed().as_secs() > 48 * 3600 {
                    return Err(format!("gave up waiting for {}", wait_for.display()));
                }
                std::thread::sleep(std::time::Duration::from_secs(5));
            }
        } else {
            save(env, a, &res)?;
            return Ok(Outcome::new("info", serde_json::to_value(&res).unwrap_or(J::Null), format!("train-eq: pending — waits for the end measurement ({})\nhint: run with --background to start it once that exists", a.wait_for.display())));
        }
    }
    if samples == 0 {
        return Err("no sample count: pass --samples or record spec.yaml (k, env_per_step)".into());
    }

    let eps = rt::load::<rt::Speed>(&env.path(paths::SPEED)).map(|s| s.env_per_step).ok().or(spec.as_ref().map(|s| s.env_per_step)).unwrap_or(1);
    let dir = env.path(".tfa/train_eq");
    let mut side = EqSide::default();
    let mut ref_samples: Vec<f64> = vec![];
    if let Some(rl) = &a.reference_logs {
        let files = reference_files(&env.path(rl))?;
        for f in files.iter().take(a.seeds as usize) {
            let rows = parse_log(&std::fs::read_to_string(f).map_err(|e| e.to_string())?, &a.metric);
            side.reference.push(final_metric(&rows).ok_or(format!("{}: no `{}` column/values", f.display(), a.metric))?);
            ref_samples.extend(rows.last().and_then(|r| r.samples));
            if let Some(w) = rows.last().and_then(|r| r.wall) {
                side.reference_wall_s.push(w);
            }
        }
    } else {
        let tmpl = match &a.reference_cmd {
            Some(c) => c.clone(),
            None => {
                let e = spec.as_ref().map(|s| s.entry.clone()).unwrap_or_default();
                if e.is_empty() {
                    return Err("no reference: pass --reference-cmd or --reference-logs (spec.yaml has no entry)".into());
                }
                let q: Vec<String> = e.iter().map(|w| if w.contains(' ') { format!("\"{w}\"") } else { w.clone() }).collect();
                format!("{} --seed {{seed}}", q.join(" "))
            }
        };
        for s in 0..a.seeds as u64 {
            let log = dir.join(format!("ref_seed{s}.csv"));
            let r = run_one(env, &subst(&tmpl, s, samples, eps, &log), &log, true, &[], &a.metric)?;
            side.reference.push(final_metric(&r.rows).unwrap_or(f64::NAN));
            side.reference_wall_s.push(r.wall);
            ref_samples.extend(r.rows.last().and_then(|r| r.samples));
        }
    }
    if a.samples.is_none() {
        if let Some(m) = ref_samples.iter().copied().fold(None, |m: Option<f64>, x| Some(m.map_or(x, |m| m.max(x)))) {
            samples = m.round() as u64;
            res.samples = samples;
        }
    }
    let mut native_rows = vec![];
    for s in 0..a.seeds as u64 {
        let log = dir.join(format!("native_seed{s}.csv"));
        let r = run_one(env, &subst(&a.native_cmd, s, samples, eps, &log), &log, false, &[], &a.metric)?;
        side.native.push(final_metric(&r.rows).unwrap_or(f64::NAN));
        side.native_wall_s.push(r.wall);
        native_rows.push(r.rows);
    }
    let ok = noninferior(&side.native, &side.reference, a.delta);
    res.noninferior = Some(ok);
    if !side.reference_wall_s.is_empty() {
        let mut wc = EqSide { reference: side.reference.clone(), reference_wall_s: side.reference_wall_s.clone(), ..Default::default() };
        for (i, rows) in native_rows.iter().enumerate() {
            let t = side.reference_wall_s.get(i).copied().unwrap_or(side.reference_wall_s[0]);
            wc.native.push(metric_at_wall(rows, t).unwrap_or_else(|| final_metric(rows).unwrap_or(f64::NAN)));
            wc.native_wall_s.push(t.min(side.native_wall_s[i]));
        }
        res.same_wallclock = Some(wc);
    }
    res.same_samples = side.clone();
    res.verdict = if ok { "pass" } else { "fail" }.into();

    if !ok {
        if let Ok(c) = Contract::load(&env.path(paths::CONTRACT)) {
            let cands: Vec<String> = c.flags.iter().filter(|f| matches!(f.class, FlagClass::Numerics | FlagClass::Algorithm)).map(|f| f.name.clone()).collect();
            if !cands.is_empty() {
                let refv = side.reference.clone();
                let mut trial = |off: &[String], _rep: &[String]| -> Res<bool> {
                    let log = dir.join("bisect_seed0.csv");
                    let r = run_one(env, &subst(&a.native_cmd, 0, samples, eps, &log), &log, false, &[("FTA_OFF".into(), off.join(","))], &a.metric)?;
                    Ok(noninferior(&[final_metric(&r.rows).unwrap_or(f64::NAN)], &refv, a.delta))
                };
                res.bisect = crate::bisect::search("flags", &cands, &mut trial).ok();
            }
        }
    }
    save(env, a, &res)?;
    let mut t = vec![format!(
        "train-eq (L4): {}  {} native {:.4} vs reference {:.4} (delta {}, {} seeds, {} samples)",
        res.verdict.to_uppercase(),
        a.metric,
        mean(&side.native),
        mean(&side.reference),
        a.delta,
        a.seeds,
        samples
    )];
    if let Some(wc) = &res.same_wallclock {
        t.push(format!("same wall-clock ({:.1} s): native {:.4} vs reference {:.4}", mean(&wc.reference_wall_s), mean(&wc.native), mean(&wc.reference)));
    }
    if let Some(b) = &res.bisect {
        t.push(format!("bisect (numerics/algorithm flags): {} {}", b.verdict, b.culprits.join(",")));
    }
    t.push(format!("details: {}", a.out.display()));
    Ok(Outcome::new(if ok { "pass" } else { "fail" }, serde_json::to_value(&res).unwrap_or(J::Null), t.join("\n")))
}
