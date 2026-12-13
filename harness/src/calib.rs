use crate::native_cli::Env;
use crate::util::Outcome;
use crate::util::Res;
use serde_json::{json, Value as J};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const MAX_TAGS: usize = 256;

pub fn data_dir() -> PathBuf {
    if let Ok(p) = std::env::var("FTA_DATA_DIR") {
        return PathBuf::from(p);
    }
    if let Ok(p) = std::env::var("LOCALAPPDATA") {
        return PathBuf::from(p).join("fta");
    }
    if let Ok(p) = std::env::var("XDG_DATA_HOME") {
        return PathBuf::from(p).join("fta");
    }
    PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into())).join(".local").join("share").join("fta")
}

pub fn slug(gpu: &str) -> String {
    let s: String = gpu.to_ascii_lowercase().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '-' }).collect();
    let parts: Vec<&str> = s.split('-').filter(|p| !p.is_empty()).collect();
    if parts.is_empty() { "unknown".into() } else { parts.join("-") }
}

pub fn file_in(dir: &Path, gpu: &str) -> PathBuf {
    dir.join("calib").join(format!("{}.json", slug(gpu)))
}

pub fn file(gpu: &str) -> PathBuf {
    file_in(&data_dir(), gpu)
}

pub fn load_in(dir: &Path, gpu: &str) -> J {
    std::fs::read_to_string(file_in(dir, gpu)).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_else(|| json!({"gpu": gpu, "classes": {}, "tags": []}))
}

pub fn update(cal: &mut J, class: &str, ratio: f64) {
    if !(ratio.is_finite() && ratio > 0.0) {
        return;
    }
    if !cal["classes"].is_object() {
        cal["classes"] = json!({});
    }
    let e = &mut cal["classes"][class];
    let n = e["count"].as_u64().unwrap_or(0);
    let m = e["mean_log"].as_f64().unwrap_or(0.0);
    let nm = (m * n as f64 + ratio.ln()) / (n + 1) as f64;
    *e = json!({"count": n + 1, "mean_log": nm, "factor": nm.exp()});
}

pub fn factor_of(cal: &J, class: &str) -> Option<f64> {
    cal["classes"][class]["factor"].as_f64().filter(|f| f.is_finite() && *f > 0.0)
}

pub fn record_in(dir: &Path, gpu: &str, tag: &str, samples: &[(String, f64, f64)]) -> Res<J> {
    let mut cal = load_in(dir, gpu);
    cal["gpu"] = json!(gpu);
    let tags: Vec<String> = cal["tags"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
    if tags.iter().any(|t| t == tag) {
        return Ok(json!({"file": file_in(dir, gpu).display().to_string(), "recorded": 0, "skipped": "already recorded"}));
    }
    let mut n = 0;
    for (class, measured, predicted) in samples {
        if *measured > 0.0 && *predicted > 0.0 {
            update(&mut cal, class, measured / predicted);
            n += 1;
        }
    }
    let mut tags = tags;
    tags.push(tag.to_string());
    if tags.len() > MAX_TAGS {
        tags.drain(0..tags.len() - MAX_TAGS);
    }
    cal["tags"] = json!(tags);
    cal["rule"] = json!("factor = geometric mean of measured / raw predicted us per kernel class (slot kind); tfa sol multiplies predicted_us by it");
    let f = file_in(dir, gpu);
    crate::util::write_json(&f, &cal)?;
    Ok(json!({"file": f.display().to_string(), "recorded": n}))
}

pub fn samples_from(gap: &J, sol: &J, slots: &BTreeMap<String, String>) -> Vec<(String, f64, f64)> {
    let raw = |k: &str| sol["kernels"].as_array().and_then(|a| a.iter().find(|x| x["kernel"].as_str() == Some(k)))
        .and_then(|x| x["raw_predicted_us"].as_f64().or(x["min_time_us"].as_f64()));
    gap["kernels"].as_array().into_iter().flatten().filter_map(|r| {
        let k = r["kernel"].as_str()?;
        let m = r["measured_us_per_step"].as_f64()?;
        let p = raw(k).or(r["bound_us"].as_f64())?;
        let class = slots.get(k).cloned().filter(|s| !s.is_empty()).unwrap_or_else(|| "none".into());
        Some((class, m, p))
    }).collect()
}

pub fn trusted(gap: &J, stopped: bool) -> J {
    let mut g = gap.clone();
    if stopped {
        return g;
    }
    if let Some(a) = g["kernels"].as_array_mut() {
        a.retain(|r| {
            let (m, b) = (r["measured_us_per_step"].as_f64().unwrap_or(0.0), r["bound_us"].as_f64().unwrap_or(0.0));
            b > 0.0 && m > 0.0 && m <= crate::judge::KERNEL_STUCK_X * b
        });
    }
    g
}

pub fn record_project(project: &Path, gap_path: &Path, stopped: bool) -> Res<J> {
    let rd = |p: &Path| -> Res<J> { serde_json::from_str(&std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?).map_err(|e| e.to_string()) };
    let gap = trusted(&rd(gap_path)?, stopped);
    let sol = rd(&project.join(crate::native_cli::paths::SOL))?;
    let gpu = sol["device"]["name"].as_str().unwrap_or("unknown").to_string();
    let slots: BTreeMap<String, String> = crate::contract_types::Contract::load(&project.join(crate::native_cli::paths::CONTRACT))
        .map(|c| c.kernels.iter().map(|k| (k.name.clone(), k.slot.clone())).collect()).unwrap_or_default();
    let tag = format!("{}#{}", project.display(), gap["step_us"]);
    record_in(&data_dir(), &gpu, &tag, &samples_from(&gap, &sol, &slots))
}

pub fn predict(gpu: &str, slot: Option<&str>, raw_us: f64) -> (f64, f64) {
    let cal = load_in(&data_dir(), gpu);
    match slot.and_then(|s| factor_of(&cal, s)).or_else(|| factor_of(&cal, "none").filter(|_| slot.is_none())) {
        Some(f) => (raw_us * f, f),
        None => crate::gap::predict(gpu, slot, raw_us),
    }
}

pub fn annotate(k: &mut J, gpu: &str, slot: Option<&str>) -> f64 {
    let raw = k["min_time_us"].as_f64().unwrap_or(0.0);
    let (us, r) = predict(gpu, slot, raw);
    k["raw_predicted_us"] = json!(raw);
    k["predicted_us"] = json!(us);
    k["calib_ratio"] = json!(r);
    us
}

pub fn sol_line(v: &J) -> String {
    let ks = v["kernels"].as_array().cloned().unwrap_or_default();
    let raw: f64 = ks.iter().filter_map(|k| k["raw_predicted_us"].as_f64()).sum();
    let cal: f64 = ks.iter().filter_map(|k| k["predicted_us"].as_f64()).sum();
    if raw <= 0.0 {
        return String::new();
    }
    let mut s = format!("predicted {cal:.1} us/step calibrated, {raw:.1} us/step raw\n");
    for k in ks.iter().filter(|k| (k["calib_ratio"].as_f64().unwrap_or(1.0) - 1.0).abs() > 1e-9).take(4) {
        s += &format!("  {}: raw {:.1} us x {:.2} = {:.1} us\n", k["kernel"].as_str().unwrap_or("-"), k["raw_predicted_us"].as_f64().unwrap_or(0.0),
            k["calib_ratio"].as_f64().unwrap_or(1.0), k["predicted_us"].as_f64().unwrap_or(0.0));
    }
    s
}

pub fn show(env: &Env, gpu: Option<&str>) -> Res<Outcome> {
    let dir = data_dir();
    let gpus: Vec<String> = match gpu {
        Some(g) => vec![g.to_string()],
        None => {
            let sol: J = crate::result_types::load(&env.path(crate::native_cli::paths::SOL)).unwrap_or(J::Null);
            match sol["device"]["name"].as_str() {
                Some(g) => vec![g.to_string()],
                None => std::fs::read_dir(dir.join("calib")).into_iter().flatten().flatten()
                    .filter_map(|e| e.path().file_stem()?.to_str().map(String::from)).collect(),
            }
        }
    };
    let mut out = vec![];
    let mut text = format!("calibration dir {}\n", dir.join("calib").display());
    for g in &gpus {
        let cal = load_in(&dir, g);
        text += &format!("{} ({})\n", g, file_in(&dir, g).display());
        for (c, v) in cal["classes"].as_object().into_iter().flatten() {
            text += &format!("  {c}: factor {:.3} over {} kernels\n", v["factor"].as_f64().unwrap_or(1.0), v["count"].as_u64().unwrap_or(0));
        }
        out.push(json!({"gpu": g, "file": file_in(&dir, g).display().to_string(), "classes": cal["classes"]}));
    }
    Ok(Outcome::info(json!({"dir": dir.display().to_string(), "gpus": out}), text.trim_end().to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometric_mean_running() {
        let mut cal = json!({});
        update(&mut cal, "mlp", 2.0);
        update(&mut cal, "mlp", 8.0);
        assert!((factor_of(&cal, "mlp").unwrap() - 4.0).abs() < 1e-9);
        assert_eq!(cal["classes"]["mlp"]["count"], 2);
        update(&mut cal, "mlp", 0.0);
        update(&mut cal, "mlp", f64::NAN);
        assert_eq!(cal["classes"]["mlp"]["count"], 2);
        assert!(factor_of(&cal, "sim").is_none());
    }

    #[test]
    fn slug_names() {
        assert_eq!(slug("NVIDIA GeForce RTX 5070 Ti"), "nvidia-geforce-rtx-5070-ti");
        assert_eq!(slug("  "), "unknown");
    }

    #[test]
    fn record_dedupes_and_persists() {
        let d = std::env::temp_dir().join(format!("fta-calib-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let s = vec![("sim".to_string(), 30.0, 10.0), ("sim".to_string(), 10.0, 30.0), ("mlp".into(), 5.0, 0.0)];
        let r = record_in(&d, "GPU X", "p#1", &s).unwrap();
        assert_eq!(r["recorded"], 2);
        assert_eq!(record_in(&d, "GPU X", "p#1", &s).unwrap()["recorded"], 0);
        let cal = load_in(&d, "GPU X");
        assert!((factor_of(&cal, "sim").unwrap() - 1.0).abs() < 1e-9);
        assert!(factor_of(&cal, "mlp").is_none());
        record_in(&d, "GPU X", "p#2", &[("sim".into(), 40.0, 10.0)]).unwrap();
        let cal = load_in(&d, "GPU X");
        assert!((factor_of(&cal, "sim").unwrap() - 4f64.powf(1.0 / 3.0)).abs() < 1e-9);
        assert_eq!(cal["classes"]["sim"]["count"], 3);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn samples_use_raw_prediction() {
        let gap = json!({"kernels": [{"kernel": "a", "measured_us_per_step": 9.0, "bound_us": 3.0}, {"kernel": "b", "class": "not-measured"}]});
        let sol = json!({"kernels": [{"kernel": "a", "min_time_us": 3.0, "raw_predicted_us": 3.0, "predicted_us": 6.0}]});
        let slots: BTreeMap<String, String> = [("a".to_string(), "sim".to_string())].into();
        assert_eq!(samples_from(&gap, &sol, &slots), vec![("sim".to_string(), 9.0, 3.0)]);
    }

    #[test]
    fn slow_rounds_teach_nothing() {
        let gap = json!({"kernels": [{"kernel": "a", "measured_us_per_step": 270.0, "bound_us": 10.0}, {"kernel": "b", "measured_us_per_step": 25.0, "bound_us": 10.0}]});
        let names = |g: &J| g["kernels"].as_array().unwrap().iter().map(|r| r["kernel"].as_str().unwrap().to_string()).collect::<Vec<_>>();
        assert_eq!(names(&trusted(&gap, false)), vec!["b"]);
        assert_eq!(names(&trusted(&gap, true)), vec!["a", "b"]);
    }
}
