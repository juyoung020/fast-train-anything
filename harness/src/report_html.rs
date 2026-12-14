use crate::native_cli::{paths, Env};
use crate::result_types::{load, Speed};
use crate::util::Res;
use serde_json::{json, Value as J};
use std::path::{Path, PathBuf};
use std::process::Command;

pub const REPORT_HTML: &str = ".tfa/final/report.html";

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

fn num(v: &J, d: usize) -> String {
    v.as_f64().map(|x| format!("{x:.d$}")).unwrap_or_else(|| "-".into())
}

fn prof(env: &Env, args: &[&str], dirs: &[&Path]) -> Res<J> {
    let fp = crate::baseline::fta_prof_path(env, None)?;
    let mut c = if fp.extension().is_some_and(|e| e == "py") {
        let mut c = Command::new(crate::util::resolve_prog(&crate::baseline::python(None)));
        c.arg(&fp);
        c
    } else {
        Command::new(&fp)
    };
    c.arg("--json").arg(args[0]);
    for d in dirs {
        c.arg(d);
    }
    c.args(&args[1..]).current_dir(&env.project);
    let o = c.output().map_err(|e| format!("fta-prof {}: {e}", args[0]))?;
    let out = String::from_utf8_lossy(&o.stdout);
    let v = out.lines().rev().find_map(|l| serde_json::from_str::<J>(l.trim()).ok().filter(|v| v.is_object()))
        .or_else(|| serde_json::from_str::<J>(out.trim()).ok());
    match v {
        Some(v) if o.status.success() => Ok(v),
        _ => Err(format!("fta-prof {} failed: {}{}", args[0], crate::util::clip(out.trim(), 300), crate::util::clip(String::from_utf8_lossy(&o.stderr).trim(), 300))),
    }
}

fn speed(p: &Path) -> Option<(f64, f64, String)> {
    let s: Speed = load(p).ok()?;
    let eps = if s.env_steps_per_s > 0.0 { s.env_steps_per_s } else if s.step_median_us > 0.0 { s.env_per_step.max(1) as f64 * 1e6 / s.step_median_us } else { return None };
    Some((eps, s.step_median_us, s.confidence))
}

fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let o = Command::new("git").args(args).current_dir(dir).output().ok()?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).to_string())
}

fn files_under(dir: &Path, base: &Path, out: &mut Vec<String>) {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            if e.file_name() != ".git" && e.file_name() != "target" {
                files_under(&p, base, out);
            }
        } else {
            out.push(p.strip_prefix(base).unwrap_or(&p).display().to_string().replace('\\', "/"));
        }
    }
}

fn section_speed(env: &Env, flow: &J) -> String {
    let st = speed(&env.path(paths::SPEED));
    let summary: J = load(&env.path(".tfa/baseline/prof/summary.json")).unwrap_or(J::Null);
    let base = if summary["kernels_total"].as_f64().unwrap_or(0.0) > 0.0 || summary["top_kernels"].as_array().is_some_and(|a| !a.is_empty()) { "원본(PyTorch GPU)" } else { "원본(CPU)" }.to_string();
    let en = speed(&env.path(".tfa/final/speed.json"));
    let row = |n: &str, s: &Option<(f64, f64, String)>| match s {
        Some((e, u, c)) => format!("<tr><td>{n}</td><td>{e:.1}</td><td>{u:.1}</td><td>{}</td></tr>", esc(c)),
        None => format!("<tr><td>{n}</td><td colspan=\"3\">측정 없음</td></tr>"),
    };
    let x = match (&st, &en) {
        (Some(a), Some(b)) if a.0 > 0.0 && b.0 >= a.0 => format!("<p class=\"big\">{base} 대비 {:.2}배 빠름</p>", b.0 / a.0),
        (Some(a), Some(b)) if b.0 > 0.0 => format!("<p class=\"big\">{base} 대비 {:.2}배 느림</p>", a.0 / b.0),
        _ => String::new(),
    };
    let best = flow["best"]["round"].as_u64().map(|r| format!("<p>검증 통과한 최고 라운드: r{r}</p>")).unwrap_or_default();
    format!("<h2 id=\"speed\">속도: 원본 대 결과</h2>\n<table class=\"speed\"><tr><th>측정</th><th>환경 스텝/초</th><th>스텝 µs</th><th>신뢰도</th></tr>{}{}</table>{x}{best}\n",
        row(&base, &st), row("결과(네이티브)", &en))
}

fn section_diff(env: &Env) -> String {
    let (a, b) = (env.path(paths::BASELINE_PROF), env.path(paths::FINAL_PROF));
    let mut h = String::from("<h2 id=\"kernels\">커널별 비교 (fta-prof diff, 원본 프로파일 대 최종 측정)</h2>\n");
    if !a.join("summary.json").exists() && !a.join("session.json").exists() && !a.join("session.bin").exists() {
        return h + "<p>원본 프로파일 없음 (.tfa/baseline/prof)</p>\n";
    }
    match prof(env, &["diff", "--limit", "30"], &[&a, &b]) {
        Ok(v) => {
            h += &format!("<p>판정: <b>{}</b>; 스텝 {} µs &rarr; {} µs; GPU 유휴 {}% &rarr; {}%</p>\n", esc(v["verdict"].as_str().unwrap_or("-")),
                num(&v["step_us"]["a"], 1), num(&v["step_us"]["b"], 1), num(&v["gpu_idle_pct"]["a"], 1), num(&v["gpu_idle_pct"]["b"], 1));
            h += "<table class=\"kdiff\"><tr><th>커널</th><th>상태</th><th>원본 µs/스텝</th><th>결과 µs/스텝</th><th>차이 µs/스텝</th><th>원본 호출</th><th>결과 호출</th></tr>\n";
            for k in v["kernels"].as_array().into_iter().flatten() {
                h += &format!("<tr class=\"krow\"><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>\n", esc(k["name"].as_str().unwrap_or("-")), esc(k["status"].as_str().unwrap_or("-")),
                    num(&k["us_per_step_a"], 2), num(&k["us_per_step_b"], 2), num(&k["delta_us_per_step"], 2), k["calls_a"], k["calls_b"]);
            }
            h += "</table>\n";
            let fx: Vec<String> = v["findings_fixed"].as_array().into_iter().flatten().filter_map(|x| x.as_str()).map(esc).collect();
            let nw: Vec<String> = v["findings_new"].as_array().into_iter().flatten().filter_map(|x| x.as_str()).map(esc).collect();
            if !fx.is_empty() || !nw.is_empty() {
                h += &format!("<p>해결된 발견: {}; 새 발견: {}</p>\n", if fx.is_empty() { "-".into() } else { fx.join(", ") }, if nw.is_empty() { "-".into() } else { nw.join(", ") });
            }
        }
        Err(e) => h += &format!("<p class=\"err\">{}</p>\n", esc(&e)),
    }
    h
}

fn section_flame(env: &Env, cpu: bool) -> String {
    let dir = env.path(paths::FINAL_PROF);
    let mut h = String::from("<h2 id=\"flame\">최종 측정의 플레임 그래프 (fta-prof flame)</h2>\n");
    let tries: Vec<Vec<&str>> = if cpu { vec![vec!["flame"]] } else { vec![vec!["flame", "--gpu"], vec!["flame"]] };
    let mut last = String::from("no end measurement at .tfa/final/prof");
    for t in tries {
        if !dir.exists() {
            break;
        }
        match prof(env, &t, &[&dir]) {
            Ok(v) if v["total"].as_u64().unwrap_or(1) > 0 => {
                let svg = v["svg"].as_str().map(PathBuf::from).map(|p| if p.is_absolute() { p } else { env.path(&p) }).and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
                let svg = match svg.find("<svg") { Some(i) => svg[i..].to_string(), None => String::new() };
                h += &format!("<p>단위: {}, 합계 {}</p>\n", esc(v["unit"].as_str().unwrap_or("-")), v["total"]);
                if svg.is_empty() {
                    h += "<p>fta-prof flame 이 svg 를 만들지 않음</p>\n";
                } else {
                    h += &format!("<div class=\"flame\">{svg}</div>\n");
                }
                h += "<table class=\"paths\"><tr><th>%</th><th>가중치</th><th>스택</th></tr>\n";
                for p in v["top_paths"].as_array().into_iter().flatten().take(15) {
                    h += &format!("<tr><td>{}</td><td>{}</td><td><code>{}</code></td></tr>\n", num(&p["pct"], 1), p["weight"], esc(p["stack"].as_str().unwrap_or("")));
                }
                return h + "</table>\n";
            }
            Ok(_) => last = "fta-prof flame: no samples".into(),
            Err(e) => last = e,
        }
    }
    h + &format!("<p class=\"err\">{}</p>\n", esc(&last))
}

fn section_findings(env: &Env) -> String {
    let dir = env.path(paths::FINAL_PROF);
    let mut h = String::from("<h2 id=\"findings\">최종 측정의 발견 (fta-prof findings)</h2>\n");
    let fs: Vec<J> = match prof(env, &["findings"], &[&dir]) {
        Ok(v) => v["findings"].as_array().cloned().unwrap_or_default(),
        Err(_) => load::<J>(&dir.join("summary.json")).ok().and_then(|s| s["findings"].as_array().cloned()).unwrap_or_default(),
    };
    if fs.is_empty() {
        return h + "<p>발견 없음</p>\n";
    }
    h += "<table class=\"findings\"><tr><th>발견</th><th>위치</th><th>심각도 %</th><th>예상 이득 %</th><th>기법</th><th>근거</th></tr>\n";
    for f in &fs {
        let tech: Vec<String> = f["techniques"].as_array().into_iter().flatten().filter_map(|x| x.as_str()).map(esc).collect();
        h += &format!("<tr><td>{}</td><td>{}</td><td>{:.1}</td><td>{:.1}</td><td>{}</td><td>{}</td></tr>\n", esc(f["id"].as_str().unwrap_or("-")), esc(f["where_"].as_str().or(f["where"].as_str()).unwrap_or("-")),
            100.0 * f["severity"].as_f64().unwrap_or(0.0), 100.0 * f["expected_gain"].as_f64().unwrap_or(0.0), tech.join(", "), esc(&crate::util::clip(f["evidence"].as_str().unwrap_or(""), 300)));
    }
    h + "</table>\n"
}

fn section_rounds(env: &Env, flow: &J) -> String {
    let mut rounds: Vec<u64> = std::fs::read_dir(env.path(".tfa/final/rounds")).into_iter().flatten().flatten()
        .filter_map(|e| e.file_name().to_str()?.strip_prefix('r')?.parse::<u64>().ok()).collect();
    let judges: Vec<J> = flow["events"].as_array().into_iter().flatten().filter_map(|e| e["judge"].as_object().map(|_| e["judge"].clone())).collect();
    let cands = crate::util::read_jsonl(&env.path(crate::judge::CANDIDATES)).unwrap_or_default();
    let run_id = flow["started"].to_string();
    for j in judges.iter().chain(cands.iter().filter(|c| c["run_id"].to_string() == run_id)) {
        if let Some(r) = j["candidate"]["round"].as_u64().or(j["round"].as_u64()) {
            if !rounds.contains(&r) {
                rounds.push(r);
            }
        }
    }
    rounds.sort();
    let mut h = String::from("<h2 id=\"rounds\">라운드별 판정</h2>\n<table class=\"rounds\"><tr><th>라운드</th><th>환경 스텝/초</th><th>스텝 µs</th><th>결정</th><th>이유</th></tr>\n");
    if rounds.is_empty() {
        return h + "<tr><td colspan=\"5\">no measured round</td></tr></table>\n";
    }
    let reverted: Vec<u64> = flow["events"].as_array().into_iter().flatten().filter_map(|e| e["reverted_round"].as_u64()).collect();
    for r in rounds {
        let sp = speed(&env.path(format!(".tfa/final/rounds/r{r}/speed.json")))
            .or_else(|| flow["measurements"].as_array().into_iter().flatten().find(|m| m["kind"] == "final" && m["round"].as_u64() == Some(r) && m["ok"] == json!(true))
                .map(|m| (m["env_steps_per_s"].as_f64().unwrap_or(0.0), m["step_us"].as_f64().unwrap_or(0.0), String::new())));
        let j = judges.iter().rev().find(|j| j["candidate"]["round"].as_u64() == Some(r))
            .map(|j| (j["decision"].as_str().or(j["candidate"]["decision"].as_str()).unwrap_or("-").to_string(), j["candidate"]["reason"].as_str().or(j["reason"].as_str()).unwrap_or("").to_string()))
            .or_else(|| cands.iter().rev().find(|c| c["round"].as_u64() == Some(r)).map(|c| (c["decision"].as_str().unwrap_or("-").to_string(), c["reason"].as_str().unwrap_or("").to_string())));
        let (d, why) = j.unwrap_or_else(|| ("판정 없음".into(), String::new()));
        let d = if reverted.contains(&r) { format!("{d} (되돌림: 최고보다 빠르지 않음)") } else { d };
        let (e, u) = sp.map(|s| (format!("{:.1}", s.0), format!("{:.1}", s.1))).unwrap_or(("-".into(), "-".into()));
        h += &format!("<tr class=\"round\"><td>r{r}</td><td>{e}</td><td>{u}</td><td class=\"decision\">{}</td><td>{}</td></tr>\n", esc(&d), esc(&crate::util::clip(&why, 400)));
    }
    h + "</table>\n"
}

fn section_code(env: &Env, flow: &J) -> String {
    let native = env.path(paths::NATIVE);
    let mut h = String::from("<h2 id=\"code\">에이전트별 작성 코드</h2>\n");
    let c = crate::contract_types::Contract::load(&env.path(paths::CONTRACT)).ok();
    let mut mods: Vec<(String, String)> = c.as_ref().map(|c| c.modules.iter().map(|(m, d)| (m.clone(), d.dir.clone())).collect()).unwrap_or_default();
    if mods.is_empty() {
        mods = crate::native_cli::MODULES.iter().map(|m| (m.to_string(), m.to_string())).collect();
    }
    let roles = |m: &str| -> Vec<String> {
        let mut v: Vec<String> = flow["agents"].as_array().into_iter().flatten().filter(|a| a["key"].as_str() == Some(m)).filter_map(|a| a["role"].as_str().map(String::from)).collect();
        v.dedup();
        v
    };
    let planners = flow["agents"].as_array().into_iter().flatten().filter(|a| a["role"] == "planner").count();
    if planners > 0 {
        h += &format!("<p>설계자: {planners}회 실행; 계약서는 native/contract.yaml</p>\n");
    }
    let is_git = native.join(".git").exists() && git(&native, &["rev-parse", "HEAD"]).is_some();
    let root = if is_git { git(&native, &["rev-list", "--max-parents=0", "HEAD"]).and_then(|s| s.lines().last().map(|l| l.trim().to_string())) } else { None };
    for (m, dir) in mods {
        let rs = roles(&m);
        let who = if rs.is_empty() { "no agent".to_string() } else { rs.join(", ") };
        h += &format!("<h3 class=\"module\">{} <small>({})</small></h3>\n", esc(&m), esc(&who));
        let dir = dir.trim_matches('/').to_string();
        if let Some(r) = &root {
            let stat = git(&native, &["diff", "--stat", r, "HEAD", "--", &dir]).unwrap_or_default();
            let d = git(&native, &["diff", r, "HEAD", "--", &dir]).unwrap_or_default();
            if d.trim().is_empty() {
                h += "<p>생성된 뼈대 이후 변경 없음</p>\n";
            } else {
                h += &format!("<pre class=\"stat\">{}</pre>\n<details><summary>변경 내용</summary><pre class=\"diff\">{}</pre></details>\n", esc(stat.trim_end()), esc(&crate::util::clip(&d, 200_000)));
            }
        } else {
            let mut fs = vec![];
            files_under(&native.join(&dir), &native, &mut fs);
            fs.sort();
            h += &format!("<pre class=\"files\">{}</pre>\n", if fs.is_empty() { "파일 없음".into() } else { esc(&fs.join("\n")) });
        }
    }
    h
}

fn section_structure(env: &Env) -> String {
    let Ok(g) = load::<J>(&env.path(".tfa/gap.json")) else { return String::new() };
    let mut h = format!("<h2 id=\"structure\">최종 측정의 구조 (tfa native structure)</h2>\n<p>{}</p>\n<table class=\"structure\"><tr>{}</tr>\n", esc(&crate::gap::structure_step(&g)), crate::gap::STRUCTURE_HEAD.iter().map(|x| format!("<th>{}</th>", esc(x))).collect::<String>());
    for r in crate::gap::structure_rows(&g) {
        h += &format!("<tr>{}</tr>\n", r.iter().map(|x| format!("<td>{}</td>", esc(x))).collect::<String>());
    }
    h + "</table>\n"
}

pub fn write(env: &Env) -> Res<PathBuf> {
    let flow: J = load(&env.path(paths::FLOW)).unwrap_or(J::Null);
    let cpu = !env.path(paths::FINAL_PROF).join("gpu.folded").exists() && env.path(paths::FINAL_PROF).join("cpu.folded").exists();
    let body = [section_speed(env, &flow), section_structure(env), section_diff(env), section_flame(env, cpu), section_findings(env), section_rounds(env, &flow), section_code(env, &flow)].concat();
    let fail = flow["fail"].as_str().map(|f| format!("<p class=\"err\">실행 실패: {}</p>\n", esc(f))).unwrap_or_default();
    let html = format!("<!DOCTYPE html>\n<html lang=\"ko\"><head><meta charset=\"utf-8\"><title>tfa 실행 보고서</title>\n<style>\nbody{{font-family:system-ui,sans-serif;margin:2em;max-width:1200px;color:#222}}\ntable{{border-collapse:collapse;margin:.5em 0}}td,th{{border:1px solid #ccc;padding:3px 8px;text-align:left;vertical-align:top}}th{{background:#f2f2f2}}\n.big{{font-size:1.6em;font-weight:bold}}.err{{color:#b00}}pre{{background:#f7f7f7;padding:.5em;overflow:auto;max-height:40em}}.flame svg{{max-width:100%;height:auto}}\n</style></head><body>\n<h1>tfa run report</h1>\n<p>project: {}</p>\n{fail}{body}</body></html>\n",
        esc(&std::path::absolute(&env.project).unwrap_or(env.project.clone()).display().to_string()));
    let out = env.path(REPORT_HTML);
    std::fs::create_dir_all(out.parent().unwrap()).map_err(|e| e.to_string())?;
    std::fs::write(&out, html).map_err(|e| e.to_string())?;
    Ok(out)
}

pub fn open(p: &Path) -> Res {
    let r = if cfg!(windows) {
        Command::new("cmd").args(["/C", "start", ""]).arg(p).status()
    } else if cfg!(target_os = "macos") {
        Command::new("open").arg(p).status()
    } else {
        Command::new("xdg-open").arg(p).status()
    };
    r.map(|_| ()).map_err(|e| format!("open {}: {e}", p.display()))
}
