use crate::aggregate::{aggregate, anyhow_lite::Result};
use crate::model::*;
use serde_json::{json, Value as J};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

// ---------------------------------------------------------------- query
pub fn query(root: &Path, bottleneck: Option<String>, category: Option<String>, technique: Option<String>, domain: Option<String>, text: Option<String>) {
    let recs: Vec<RepoRec> = load_records(root).into_iter().filter_map(|l| l.rec.ok()).collect();
    if let Some(d) = &domain {
        for r in recs.iter().filter(|r| r.domains.contains(d)) {
            println!("{}  [{}]  {}", r.repo, r.relevance.clone().unwrap_or_default(), r.summary.clone().unwrap_or_default());
            for t in &r.techniques {
                println!("    - {}", t.id);
            }
        }
        return;
    }
    let aggs = aggregate(&recs);
    let mut list: Vec<_> = aggs
        .values()
        .filter(|a| bottleneck.as_ref().map_or(true, |b| a.bottlenecks.contains(b)))
        .filter(|a| category.as_ref().map_or(true, |c| &a.category() == c))
        .filter(|a| technique.as_ref().map_or(true, |t| &a.id == t))
        .filter(|a| {
            text.as_ref().map_or(true, |q| {
                let q = q.to_lowercase();
                a.id.contains(&q)
                    || a.names.keys().any(|n| n.to_lowercase().contains(&q))
                    || a.uses.iter().any(|u| u.tech.training_use.as_deref().unwrap_or("").to_lowercase().contains(&q))
            })
        })
        .collect();
    list.sort_by(|x, y| y.repo_count().cmp(&x.repo_count()));
    for a in list {
        println!("{}  ({})  [{}]  repos={}", a.id, a.name(), a.category(), a.repo_count());
        if technique.is_some() {
            for u in &a.uses {
                println!("  * {}", u.rec.repo);
                for e in &u.tech.evidence {
                    if let Some(p) = &e.path {
                        println!("      {}", blob_url(&u.rec.repo, &u.rec.commit, p));
                    }
                }
                if let Some(eff) = &u.tech.effect {
                    println!("      effect: {}", vs(eff));
                }
                if let Some(t) = &u.tech.training_use {
                    println!("      training: {t}");
                }
            }
        }
    }
}

// ---------------------------------------------------------------- evidence
pub fn check_evidence(root: &Path, only: Option<String>, jobs: usize) -> Result<usize> {
    let recs: Vec<RepoRec> = load_records(root).into_iter().filter_map(|l| l.rec.ok()).collect();
    let cache_path = root.join("work").join("evidence_cache.json");
    let cache: BTreeMap<String, bool> = fs::read_to_string(&cache_path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    let mut todo: Vec<(String, String, String)> = vec![]; // key, repo@ref, path
    for r in recs.iter().filter(|r| !r.is_doc() && only.as_ref().map_or(true, |o| &r.repo == o)) {
        let rf = r.commit.clone().unwrap_or_else(|| "HEAD".into());
        for t in &r.techniques {
            for e in &t.evidence {
                if let Some(p) = &e.path {
                    let p = p.trim().trim_start_matches('/').to_string();
                    if p.is_empty() || p.starts_with("http") {
                        continue;
                    }
                    let key = format!("{}@{}:{}", r.repo, rf, p);
                    if !cache.contains_key(&key) && !todo.iter().any(|x| x.0 == key) {
                        todo.push((key, format!("{}@{}", r.repo, rf), p));
                    }
                }
            }
        }
    }
    println!("evidence paths to check: {} (cached {})", todo.len(), cache.len());
    let cache = Arc::new(Mutex::new(cache));
    let queue = Arc::new(Mutex::new(todo));
    let mut hs = vec![];
    for _ in 0..jobs.max(1) {
        let (cache, queue) = (cache.clone(), queue.clone());
        hs.push(std::thread::spawn(move || loop {
            let item = queue.lock().unwrap().pop();
            let Some((key, rr, path)) = item else { break };
            let (repo, rf) = rr.split_once('@').unwrap();
            let url = format!("repos/{repo}/contents/{}?ref={rf}", encode_path(&path));
            let ok = Command::new("gh")
                .args(["api", &url, "--silent"])
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            cache.lock().unwrap().insert(key, ok);
        }));
    }
    for h in hs {
        let _ = h.join();
    }
    let cache = cache.lock().unwrap();
    fs::write(&cache_path, serde_json::to_string_pretty(&*cache)?)?;
    let bad: Vec<&String> = cache
        .iter()
        .filter(|(k, ok)| !**ok && only.as_ref().map_or(true, |o| k.starts_with(&format!("{o}@"))))
        .map(|(k, _)| k)
        .collect();
    for b in &bad {
        println!("  MISSING {b}");
    }
    println!("missing evidence paths: {}", bad.len());
    Ok(bad.len())
}

fn encode_path(p: &str) -> String {
    p.chars()
        .map(|c| match c {
            ' ' => "%20".to_string(),
            '#' => "%23".to_string(),
            '?' => "%3F".to_string(),
            c => c.to_string(),
        })
        .collect()
}

// ---------------------------------------------------------------- bench
pub struct BenchOpts {
    pub name: String,
    pub warmup: usize,
    pub metric_prefix: Option<String>,
    pub out_dir: PathBuf,
    pub cmd: Vec<String>,
    pub micro: bool,
    pub speed: crate::benchx::Speed,
}

#[allow(dead_code)]
fn capture(cmd: &str, args: &[&str]) -> Option<String> {
    let o = Command::new(cmd).args(args).output().ok()?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

/// Last occurrence of `<prefix><number>` in the output.
fn parse_metric(out: &str, prefix: &str) -> Option<f64> {
    let mut found = None;
    for line in out.lines() {
        let mut rest = line;
        while let Some(i) = rest.find(prefix) {
            rest = &rest[i + prefix.len()..];
            let num: String = rest
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_digit() || matches!(c, '.' | 'e' | 'E' | '-' | '+'))
                .collect();
            if let Ok(v) = num.parse::<f64>() {
                found = Some(v);
            }
        }
    }
    found
}

#[allow(dead_code)]
fn stats(xs: &[f64]) -> J {
    if xs.is_empty() {
        return J::Null;
    }
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len() as f64;
    let mean = s.iter().sum::<f64>() / n;
    let var = s.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n.max(1.0);
    let med = if s.len() % 2 == 1 { s[s.len() / 2] } else { (s[s.len() / 2 - 1] + s[s.len() / 2]) / 2.0 };
    json!({"n": s.len(), "min": s[0], "max": s[s.len()-1], "median": med, "mean": mean,
           "rel_stdev": if mean != 0.0 { var.sqrt() / mean.abs() } else { 0.0 }, "values": xs})
}

pub fn bench(o: BenchOpts) -> Result<PathBuf> {
    use crate::benchx::{run_timed_pad, steady_reason, AUTO_MAX, STEADY_WINDOW};
    if o.cmd.is_empty() {
        return Err("no command given after --".into());
    }
    let dir = std::env::current_dir()?;
    let t_start = std::time::Instant::now();
    let deadline = t_start + std::time::Duration::from_secs_f64(o.speed.budget_s.max(0.1));
    // Ok(None) = killed at the budget deadline
    let run = |i: usize, warm: bool| -> Result<Option<crate::benchx::Run>> {
        let r = run_timed_pad(&o.cmd, &dir, 0, Some(deadline))?;
        if r.timed_out {
            return Ok(None);
        }
        if !r.ok {
            return Err(format!("run {i} failed:\n{}", crate::util::clip(&r.out, 1500)).into());
        }
        eprintln!("{} {i}: {:.3}s", if warm { "warmup" } else { "run" }, r.wall);
        Ok(Some(r))
    };
    for i in 0..o.warmup {
        if run(i, true)?.is_none() {
            return Err(format!("budget {}s ran out during warm-up — raise --budget", o.speed.budget_s).into());
        }
    }
    let warmup_s = t_start.elapsed().as_secs_f64();
    let t_measure = std::time::Instant::now();
    let (mut times, mut cpus, mut metrics, mut micro_rows, mut warns) = (vec![], vec![], vec![], vec![], vec![]);
    let max_n = o.speed.fixed.unwrap_or(AUTO_MAX).max(1);
    let mut stop = format!("iteration limit {max_n}");
    for i in 0..max_n {
        if std::time::Instant::now() >= deadline {
            stop = format!("budget {}s", o.speed.budget_s);
            break;
        }
        let Some(r) = run(i, false)? else {
            stop = format!("budget {}s (run killed at the deadline and discarded)", o.speed.budget_s);
            break;
        };
        times.push(r.wall);
        if let Some(c) = r.cpu {
            cpus.push(c);
        }
        if let Some(m) = o.metric_prefix.as_deref().and_then(|p| parse_metric(&r.out, p)) {
            metrics.push(m);
        }
        if o.micro {
            let m = crate::benchx::parse_micro(&r.out);
            for w in crate::benchx::micro_warnings(&m, r.wall) {
                if !warns.contains(&w) {
                    warns.push(w);
                }
            }
            micro_rows.push(m);
        }
        if o.speed.fixed.is_none() && o.speed.steady {
            if let Some(why) = steady_reason(&times, o.speed.cv) {
                stop = why;
                break;
            }
        }
    }
    if times.is_empty() {
        return Err(format!("no timed run finished inside the budget {}s — raise --budget", o.speed.budget_s).into());
    }
    if o.speed.fixed.is_some_and(|f| times.len() < f) || (o.speed.fixed.is_none() && stop.starts_with("budget") && times.len() < STEADY_WINDOW) {
        warns.push(format!("{stop} reached after {} runs — not steady; raise --budget for firmer numbers", times.len()));
    }
    let measure_s = t_measure.elapsed().as_secs_f64();
    let (mild, severe) = crate::benchx::tukey(&times);
    if mild.contains(&0) || severe.contains(&0) {
        warns.push("first timed run is an outlier — warm-up too short?".to_string());
    }
    let ts = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let rec = json!({
        "name": o.name, "unix_time": ts, "command": o.cmd, "warmup": o.warmup,
        "wall_seconds": crate::benchx::stats(&times), "cpu_seconds": crate::benchx::stats(&cpus),
        "metric_prefix": o.metric_prefix, "metric": crate::benchx::stats(&metrics),
        "tukey_outliers": {"mild": mild, "severe": severe},
        "micro": if o.micro { json!(micro_rows) } else { J::Null },
        "measurement": {"budget_s": o.speed.budget_s, "total_s": t_start.elapsed().as_secs_f64(), "warmup_s": warmup_s, "measure_s": measure_s,
            "warmup_discarded": o.warmup, "timed_runs": times.len(), "stop": stop, "fixed_runs": o.speed.fixed},
        "warnings": warns,
        "provenance": crate::benchx::provenance(&dir),
    });
    fs::create_dir_all(&o.out_dir)?;
    let path = o.out_dir.join(format!("{}-{}.json", o.name, ts));
    fs::write(&path, serde_json::to_string_pretty(&rec)?)?;
    let w = &rec["wall_seconds"];
    println!("median {:.4}s  rel_stdev {:.1}%  -> {}", w["median"].as_f64().unwrap_or(0.0), 100.0 * w["rel_stdev"].as_f64().unwrap_or(0.0), path.display());
    let ms = &rec["measurement"];
    println!("measured {} runs in {:.1}s (total {:.1}s of budget {}s, warm-up {} discarded); stop: {}", ms["timed_runs"], ms["measure_s"].as_f64().unwrap_or(0.0), ms["total_s"].as_f64().unwrap_or(0.0), o.speed.budget_s, o.warmup, ms["stop"].as_str().unwrap_or(""));
    if let Some(m) = rec["metric"]["median"].as_f64() {
        println!("metric median {m}");
    }
    for w in rec["warnings"].as_array().unwrap() {
        println!("WARN {}", w.as_str().unwrap_or(""));
    }
    Ok(path)
}

pub fn compare(a: &Path, b: &Path) -> Result {
    let ra: J = serde_json::from_str(&fs::read_to_string(a)?)?;
    let rb: J = serde_json::from_str(&fs::read_to_string(b)?)?;
    let med = |r: &J, k: &str| r[k]["median"].as_f64();
    println!("A: {}  B: {}", a.display(), b.display());
    if let (Some(x), Some(y)) = (med(&ra, "wall_seconds"), med(&rb, "wall_seconds")) {
        println!("wall median  A {:.4}s  B {:.4}s  speedup A/B = {:.3}x", x, y, x / y);
    }
    if let (Some(x), Some(y)) = (med(&ra, "metric"), med(&rb, "metric")) {
        println!("metric median A {x}  B {y}  ratio B/A = {:.3}x (metric assumed higher-is-better)", y / x);
    }
    let vals = |r: &J| -> Vec<f64> { r["wall_seconds"]["values"].as_array().map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default() };
    let (bv, lo, hi) = crate::benchx::bootstrap_change(&vals(&ra), &vals(&rb), 1.0, 2000, 7);
    println!("bootstrap (B vs A wall, 1% noise threshold): {bv}, 95% CI of change {lo:.2}%..{hi:.2}%");
    let mut warn = vec![];
    for (tag, r) in [("A", &ra), ("B", &rb)] {
        if let Some(rs) = r["wall_seconds"]["rel_stdev"].as_f64() {
            if rs > 0.10 {
                warn.push(format!("{tag}: run-to-run spread {:.0}% > 10% — add warmup/repeats or check a busy GPU", rs * 100.0));
            }
        }
        let (mn, mx) = (r["wall_seconds"]["min"].as_f64(), r["wall_seconds"]["max"].as_f64());
        if let (Some(mn), Some(mx)) = (mn, mx) {
            if mn > 0.0 && mx / mn > 10.0 {
                warn.push(format!("{tag}: max/min > 10x — compilation or caching inside the timed runs?"));
            }
        }
        if r["provenance"]["git_dirty"].as_bool() == Some(true) {
            warn.push(format!("{tag}: working tree dirty — result not tied to a commit"));
        }
    }
    if ra["provenance"]["gpu"] != rb["provenance"]["gpu"] {
        warn.push("different GPU between A and B".into());
    }
    if ra["command"] != rb["command"] {
        warn.push("different command lines — make sure the workload is the same".into());
    }
    for w in warn {
        println!("WARN {w}");
    }
    Ok(())
}
