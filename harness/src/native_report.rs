use crate::native_cli::{paths, Env, NativeReportArgs};
use crate::result_types::{load, SolReport, Speed, TrainEq};
use crate::status_types::Status;
use crate::util::Outcome;
use crate::util::Res;
use serde_json::{json, Value as J};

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
    let oracle: J = load(&env.path(paths::ORACLE)).unwrap_or(J::Null);
    let mut oracle_pass: Option<bool> = None;
    if let Some(cmd) = oracle["cmd"].as_str() {
        let bin = crate::kbench::native_bin(env, &None);
        let run = std::path::absolute(&bin).unwrap_or(bin);
        let ok = crate::baseline::sh(cmd, &env.project, &[("FTA_NATIVE_RUN", run.display().to_string())]).map(|o| o.status.success()).unwrap_or(false);
        oracle_pass = Some(ok);
        lines.push(format!("- 외부 오라클 `{cmd}`: {}", if ok { "통과" } else { "실패" }));
    }
    let verified = match (oracle_pass, &status) {
        (Some(o), None) => o,
        (Some(o), Some(_)) => o && verified,
        (None, _) => verified,
    };
    let open_cr = crate::contract_check::open_requests(&env.project);
    if !open_cr.is_empty() {
        lines.push(format!("- 미해결 계약 변경 요청 {}건 ({}) — 끝나지 않음: planner 가 계약·spec 에 반영해야 함",
            open_cr.len(), open_cr.iter().map(|r| r.0.as_str()).collect::<Vec<_>>().join(", ")));
    }
    let verified = verified && open_cr.is_empty();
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
    if let Some(g) = std::fs::read_to_string(env.path(".tfa/gap.json")).ok().and_then(|t| serde_json::from_str::<J>(&t).ok()) {
        if let Some(b) = g["bound_broken"].as_str() {
            lines.push(format!("- 하한 모델 오류: {b}"));
        }
        lines.push(String::new());
        lines.push("## 구조 점검표 (끝 측정)".into());
        lines.push(String::new());
        lines.push(crate::gap::structure_md(&g));
    }
    let md = lines.join("\n") + "\n";
    let out = env.path(&a.out);
    if let Some(d) = out.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    std::fs::write(&out, &md).map_err(|e| format!("{}: {e}", out.display()))?;

    let wrote_back = write_back(env, &en, &sol_raw).unwrap_or(false);
    let artifacts: Vec<String> = kernels_svg(env, &sol_raw).into_iter().collect();
    let gap_path = env.path(".tfa/gap.json");
    let judge = if gap_path.exists() { std::fs::read_to_string(env.path(crate::judge::JUDGE_OUT)).ok().and_then(|t| serde_json::from_str::<J>(&t).ok()) } else { None };
    let stopped = judge.as_ref().is_some_and(|j| j["decision"] == "stop");
    let calibration = if en.is_some() && gap_path.exists() { crate::calib::record_project(&env.project, &gap_path, stopped).ok() } else { None };

    let m = |x: &Option<Meas>| x.as_ref().map(|m| json!({"env_steps_per_s": m.env_steps_per_s, "step_us": m.step_us, "confidence": m.confidence}));
    let data = json!({
        "start": m(&st), "end": m(&en), "speedup_x": ratio, "slowdown": ratio.map(|r| r < 1.0),
        "lower_bounds": {"design_env_steps_per_s": design, "ideal_env_steps_per_s": ideal},
        "verified": verified, "unverified": unverified,
        "l4": l4.as_ref().map(|t| t.verdict.clone()),
        "oracle_pass": oracle_pass, "open_change_requests": open_cr.iter().map(|r| r.0.clone()).collect::<Vec<_>>(),
        "spec_measurements_written": wrote_back, "artifacts": artifacts,
        "calibration": calibration, "judge": judge,
        "report": out.display().to_string(),
    });
    let mut data = data;
    let html = crate::report_html::write(env)?;
    data["report_html"] = json!(html.display().to_string());
    crate::result_types::save(&env.path(paths::REPORT_JSON), &data)?;
    if a.open {
        crate::report_html::open(&html)?;
    }
    let text = format!("{}\nrun report: {}", lines[2..].join("\n"), html.display());
    Ok(Outcome::new(if verified { "pass" } else { "fail" }, data, text))
}

fn write_back(env: &Env, en: &Option<Meas>, sol: &J) -> Res<bool> {
    let gap: J = load(&env.path(".tfa/gap.json")).unwrap_or(J::Null);
    let rows = gap["kernels"].as_array().cloned().unwrap_or_default();
    if en.is_none() && rows.is_empty() {
        return Ok(false);
    }
    let pred = |k: &str| sol["kernels"].as_array().and_then(|a| a.iter().find(|x| x["kernel"].as_str() == Some(k))).and_then(|x| x["predicted_us"].as_f64());
    let mut body = String::from("Latest end measurement (replaced on every end measurement).\n\n");
    if let Some(e) = en {
        body += &format!("step {:.1} us ({} env-steps/s, confidence {}); predicted step {} us\n\n", e.step_us, fmt(e.env_steps_per_s), e.confidence,
            sol["predicted_step_us"].as_f64().map(|p| format!("{p:.1}")).unwrap_or("-".into()));
    }
    let measured = |r: &J| r["measured_us_per_step"].as_f64().unwrap_or(0.0);
    if let Some(b) = rows.iter().max_by(|a, b| measured(a).partial_cmp(&measured(b)).unwrap_or(std::cmp::Ordering::Equal)) {
        body += &format!("bottleneck: {} ({:.1} us/step, class {})\n\n", b["kernel"].as_str().unwrap_or("-"), measured(b), b["class"].as_str().unwrap_or("-"));
    }
    if !rows.is_empty() {
        body += "| kernel | predicted us | bound us | measured us | class |\n|---|---|---|---|---|\n";
        for r in &rows {
            let k = r["kernel"].as_str().unwrap_or("-");
            body += &format!("| {k} | {} | {:.2} | {:.2} | {} |\n", pred(k).map(|p| format!("{p:.2}")).unwrap_or("-".into()),
                r["bound_us"].as_f64().unwrap_or(0.0), measured(r), r["class"].as_str().unwrap_or("-"));
        }
    }
    let path = env.path(paths::SPEC_DOC);
    let md = std::fs::read_to_string(&path).unwrap_or_default();
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    std::fs::write(&path, crate::glossary::replace_section(&md, "Measurements", &body)).map_err(|e| e.to_string())?;
    Ok(true)
}

fn kernels_svg(env: &Env, sol: &J) -> Option<String> {
    let gap: J = load(&env.path(".tfa/gap.json")).ok()?;
    let rows = gap["kernels"].as_array()?.clone();
    if rows.is_empty() {
        return None;
    }
    let pred = |k: &str| sol["kernels"].as_array().and_then(|a| a.iter().find(|x| x["kernel"].as_str() == Some(k))).and_then(|x| x["predicted_us"].as_f64()).unwrap_or(0.0);
    let vals: Vec<(String, f64, f64)> = rows.iter().map(|r| {
        let k = r["kernel"].as_str().unwrap_or("-").to_string();
        let p = pred(&k);
        (k, p, r["measured_us_per_step"].as_f64().unwrap_or(0.0))
    }).collect();
    let max = vals.iter().map(|v| v.1.max(v.2)).fold(0.0, f64::max).max(1e-9);
    let (w, row) = (640.0, 28.0);
    let h = 40.0 + row * vals.len() as f64;
    let mut svg = format!("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" font-family=\"sans-serif\" font-size=\"11\">\n<text x=\"8\" y=\"16\">predicted (grey) vs measured (blue) us per training step</text>\n");
    for (i, (k, p, m)) in vals.iter().enumerate() {
        let y = 28.0 + row * i as f64;
        let sc = |x: f64| 380.0 * x / max;
        svg += &format!("<text x=\"8\" y=\"{:.0}\">{k}</text><rect x=\"200\" y=\"{:.0}\" width=\"{:.1}\" height=\"9\" fill=\"#999\"/><rect x=\"200\" y=\"{:.0}\" width=\"{:.1}\" height=\"9\" fill=\"#2a6fdb\"/><text x=\"{:.0}\" y=\"{:.0}\">{p:.1} / {m:.1}</text>\n",
            y + 12.0, y, sc(*p), y + 10.0, sc(*m), 205.0 + sc(p.max(*m)), y + 12.0);
    }
    svg += "</svg>\n";
    let out = env.path(".tfa/report/kernels.svg");
    std::fs::create_dir_all(out.parent()?).ok()?;
    std::fs::write(&out, svg).ok()?;
    Some(".tfa/report/kernels.svg".into())
}
