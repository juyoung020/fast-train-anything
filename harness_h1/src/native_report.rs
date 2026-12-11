//! `tfa report --native` — Task G1. Interface: skills/training-fast-anything/interfaces.md.
//!
//! The end report is a few lines (Korean): start speed, end speed, the two lower bounds from
//! `tfa sol` (design = sum of the contract kernels' bounds, ideal = whole-step bound on this device)
//! and whether verification passes. A slowdown is stated as a slowdown. Details go to `report.json`.
use crate::native_cli::{paths, Env, NativeReportArgs};
use crate::result_types::{load, SolReport, Speed, TrainEq};
use crate::status_types::Status;
use crate::unit::Outcome;
use crate::util::Res;
use serde_json::{json, Value as J};

/// Speed of one measurement in env-steps/s, with its confidence.
#[derive(Debug, Clone, Default)]
struct Meas {
    env_steps_per_s: f64,
    step_us: f64,
    confidence: String,
}

fn start(env: &Env) -> Option<Meas> {
    let s: Speed = load(&env.path(paths::SPEED)).ok()?;
    let eps = if s.env_steps_per_s > 0.0 {
        s.env_steps_per_s
    } else if s.step_median_us > 0.0 {
        s.env_per_step.max(1) as f64 * 1e6 / s.step_median_us
    } else {
        return None;
    };
    Some(Meas { env_steps_per_s: eps, step_us: s.step_median_us, confidence: conf(&s.confidence, &s.stop) })
}

fn conf(c: &str, stop: &str) -> String {
    if !c.is_empty() {
        c.to_string()
    } else if stop == "budget" {
        "low".into()
    } else {
        "ok".into()
    }
}

/// End measurement: `.tfa/final/speed.json` if a tool wrote one, else fta-prof `summary.json`.
fn end(env: &Env, env_per_step: u64) -> Option<Meas> {
    let dir = env.path(paths::FINAL_PROF);
    if let Ok(s) = load::<Speed>(&dir.parent()?.join("speed.json")) {
        if s.env_steps_per_s > 0.0 {
            return Some(Meas { env_steps_per_s: s.env_steps_per_s, step_us: s.step_median_us, confidence: conf(&s.confidence, &s.stop) });
        }
    }
    let j: J = load(&dir.join("summary.json")).ok()?;
    let us = j["steps"]["median_us"].as_f64().filter(|x| *x > 0.0)?;
    let stop = j["measurement"]["stop"].as_str().unwrap_or("");
    let shared = j["gpu_other_processes"].as_array().map(|a| !a.is_empty()).unwrap_or(false);
    let c = if stop == "budget" { "low" } else if shared { "shared-gpu" } else { "ok" };
    Some(Meas { env_steps_per_s: env_per_step.max(1) as f64 * 1e6 / us, step_us: us, confidence: c.into() })
}

fn fmt(x: f64) -> String {
    if x >= 1e9 {
        format!("{:.2}G", x / 1e9)
    } else if x >= 1e6 {
        format!("{:.2}M", x / 1e6)
    } else if x >= 1e3 {
        format!("{:.1}k", x / 1e3)
    } else {
        format!("{x:.1}")
    }
}

pub fn run(env: &Env, a: &NativeReportArgs) -> Res<Outcome> {
    let st = start(env);
    let env_per_step = load::<Speed>(&env.path(paths::SPEED)).map(|s| s.env_per_step).unwrap_or(1);
    let en = end(env, env_per_step);
    let sol: Option<SolReport> = load(&env.path(paths::SOL)).ok();
    let sol_raw: J = load(&env.path(paths::SOL)).unwrap_or(J::Null);
    let status = Status::load(&env.path(paths::STATUS)).ok();
    let l4: Option<TrainEq> = load(&env.path(paths::TRAIN_EQ)).ok();

    // lower bounds on step time -> upper bounds on env-steps/s
    let eps_of = |step_s: f64| if step_s > 0.0 { Some(env_per_step.max(1) as f64 / step_s) } else { None };
    let ideal = sol.as_ref().and_then(|s| if s.max_env_steps_per_s > 0.0 { Some(s.max_env_steps_per_s) } else { eps_of(s.min_step_s) });
    let design = sol_raw["design_min_step_s"].as_f64().and_then(eps_of).or_else(|| {
        let s = sol.as_ref()?;
        let us: f64 = s.kernels.iter().map(|k| k.min_time_us).sum();
        eps_of(us * 1e-6)
    });

    let mut lines = vec!["# 네이티브 재구축 결과".to_string(), String::new()];
    let start_s = st.as_ref().map(|m| format!("{} env-steps/s", fmt(m.env_steps_per_s))).unwrap_or("측정 없음".into());
    lines.push(format!("- 시작 속도: {start_s}"));
    let ratio = match (&st, &en) {
        (Some(s), Some(e)) if s.env_steps_per_s > 0.0 => Some(e.env_steps_per_s / s.env_steps_per_s),
        _ => None,
    };
    let end_s = match (&en, ratio) {
        (Some(e), Some(r)) if r < 1.0 => format!("{} env-steps/s — 느려졌다: 시작보다 {:.2}배 느리다", fmt(e.env_steps_per_s), 1.0 / r),
        (Some(e), Some(r)) => format!("{} env-steps/s (시작의 {r:.2}배)", fmt(e.env_steps_per_s)),
        (Some(e), None) => format!("{} env-steps/s", fmt(e.env_steps_per_s)),
        (None, _) => "측정 없음".into(),
    };
    lines.push(format!("- 끝 속도: {end_s}"));
    let pct = |b: Option<f64>| match (b, &en) {
        (Some(b), Some(e)) => format!("{} env-steps/s (끝은 그 {:.0}%)", fmt(b), 100.0 * e.env_steps_per_s / b),
        (Some(b), None) => format!("{} env-steps/s", fmt(b)),
        (None, _) => "없음".into(),
    };
    lines.push(format!("- 하한: 설계 하한 {} · 이상 하한 {}", pct(design), pct(ideal)));

    let (verified, vline, unverified) = match &status {
        Some(s) => {
            let all: Vec<_> = s.modules.iter().flat_map(|(m, ms)| ms.cases.iter().map(move |c| (m, c))).collect();
            let bad: Vec<String> = all.iter().filter(|(_, c)| !c.pass).map(|(m, c)| format!("{m}/{}", c.name)).collect();
            if s.all_pass() {
                (true, format!("- 검증: 통과 (L1–L3 {}/{} 케이스)", all.len(), all.len()), bad)
            } else {
                let mut shown = bad.iter().take(4).cloned().collect::<Vec<_>>().join(", ");
                if bad.len() > 4 {
                    shown += &format!(" 외 {}개", bad.len() - 4);
                }
                (false, format!("- 검증: 미검증 — {}/{} 케이스 통과 못 함 ({shown})", bad.len(), all.len().max(bad.len())), bad)
            }
        }
        None => (false, "- 검증: 미검증 — native/status.json 없음".to_string(), vec![]),
    };
    lines.push(vline);
    if let Some(t) = &l4 {
        let v = if t.verdict.is_empty() { "pending" } else { &t.verdict };
        lines.push(format!("- L4 학습 결과 동등성: {v}"));
    }
    let low: Vec<String> = [("시작", &st), ("끝", &en)]
        .iter()
        .filter_map(|(n, m)| m.as_ref().filter(|m| m.confidence != "ok").map(|m| format!("{n} {}", m.confidence)))
        .collect();
    if !low.is_empty() {
        lines.push(format!("- 측정 신뢰도 낮음: {}", low.join(", ")));
    }
    let md = lines.join("\n") + "\n";
    let out = env.path(&a.out);
    if let Some(d) = out.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    std::fs::write(&out, &md).map_err(|e| format!("{}: {e}", out.display()))?;

    let m = |x: &Option<Meas>| x.as_ref().map(|m| json!({"env_steps_per_s": m.env_steps_per_s, "step_us": m.step_us, "confidence": m.confidence}));
    let data = json!({
        "start": m(&st), "end": m(&en), "speedup_x": ratio, "slowdown": ratio.map(|r| r < 1.0),
        "lower_bounds": {"design_env_steps_per_s": design, "ideal_env_steps_per_s": ideal},
        "verified": verified, "unverified": unverified,
        "l4": l4.as_ref().map(|t| t.verdict.clone()),
        "report": out.display().to_string(),
    });
    crate::result_types::save(&env.path(paths::REPORT_JSON), &data)?;
    let text = lines[2..].join("\n");
    Ok(Outcome::new(if verified { "pass" } else { "fail" }, data, text))
}
