use crate::contract_types::{Contract, DType};
use crate::native_cli::{ContractCheckArgs, Env, GoNativeArgs};
use crate::result_types as rt;
use crate::util::{Outcome, Res};
use crate::verify::st::{self, Tensors, T};
use serde_json::{json, Value as J};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

#[derive(clap::Args, Debug, Clone)]
#[command(about = "`tfa preflight` — cheap canned-agent and replay cases, one or more per CR-29 and CR-31 group, on a throwaway project")]
pub struct PreflightArgs {
    #[arg(long, help = "run only this case id, or every case whose id starts with it (e.g. p4)")]
    pub only: Option<String>,
    #[arg(long, help = "keep the throwaway projects")]
    pub keep: bool,
}

pub const CASES: &[(&str, &str, &str)] = &[
    ("p1_speed_repairs", "P1", "--speed-repairs 2 --max-repairs 0 reaches 2 end measurements"),
    ("p1_noop_repair", "P1", "a speed repair that changes nothing is re-dispatched or logged as a no-op"),
    ("p2_judge_replay", "P2", "judge replay step 1230.9, design 44.4 from current sol.json, ideal 20.0 is not replan"),
    ("p2_revert_no_candidate", "P2", "a reverted round appends no candidate row"),
    ("p3_diagnose_numbers", "P3", "the Diagnose item carries harness-measured deep/disasm numbers"),
    ("p4_revert_consistent", "P4", "slower round after a replan is reverted and sol.json, contract and header agree"),
    ("p4_failed_replan_ends", "P4", "a replan that never passes contract check ends the run with fail"),
    ("p4_change_request_folded", "P4", "a worker-filed change request reaches the plan prompt and contract check passes after folding"),
    ("p5_backslash_route", "P5", "a backslash nvcc error routes to one module repair"),
    ("p6_stale_gpu_lock", "P6", "a stale .tfa/gpu-lock of a dead pid is broken"),
    ("p7_prompt_lint", "P7", "prompts and briefs carry no stale instructions and no conflicting verify orders"),
    ("q1_kart_wall_replay", "Q1", "a kart-like kernel (10 KB local per thread, spills, step 1 s) is Diagnosed as local memory, never roofline or Stop"),
    ("q1_no_vacuous_stop", "Q1", "96 % idle and unattributed time with no big kernel is not Stop"),
    ("q3_worker_request_from_worktree", "Q3", "spec ask and contract request from a worktree land in the project"),
    ("q3_replan_then_measure", "Q3", "after a replan the flow measures before any repair"),
    ("q4_kbench_per_launch", "Q4", "kbench compares one launch against per-launch bounds (L=128)"),
    ("q4_mcp_registry_sync", "Q4", "mcp.rs and tool_registry.yaml list the same tools; every MCP parameter is a CLI option"),
];

enum V {
    Pass(String),
    Fail(String),
    Skip(String),
}

struct Ctx {
    root: PathBuf,
    fx: PathBuf,
    base: PathBuf,
}

struct P {
    dir: PathBuf,
    stub: PathBuf,
}

fn parse<A: clap::Args>(argv: &[&str]) -> A {
    use clap::Parser;
    #[derive(Parser)]
    struct W<A: clap::Args> {
        #[command(flatten)]
        a: A,
    }
    W::<A>::parse_from(std::iter::once("tfa").chain(argv.iter().copied())).a
}

fn w(p: &Path, s: &str) -> Res {
    std::fs::create_dir_all(p.parent().unwrap()).map_err(|e| e.to_string())?;
    std::fs::write(p, s).map_err(|e| format!("{}: {e}", p.display()))
}

fn copy_tree(from: &Path, to: &Path) -> Res {
    if !from.exists() {
        return Ok(());
    }
    for e in std::fs::read_dir(from).map_err(|e| format!("{}: {e}", from.display()))?.flatten() {
        let dst = to.join(e.file_name());
        if e.path().is_dir() {
            copy_tree(&e.path(), &dst)?;
        } else {
            std::fs::create_dir_all(to).map_err(|e| e.to_string())?;
            std::fs::copy(e.path(), &dst).map_err(|er| format!("{}: {er}", e.path().display()))?;
        }
    }
    Ok(())
}

fn rd(p: &Path) -> J {
    std::fs::read_to_string(p).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(J::Null)
}

fn bf(x: f64) -> f64 {
    crate::numerics::bf16_to_f32(crate::numerics::f32_to_bf16(x as f32)) as f64
}

fn truth(low: bool, seed: u64) -> Tensors {
    let mut r = crate::util::Rng(5 + seed * 101);
    let x: Vec<f64> = (0..32).map(|_| r.f64() - 0.5).collect();
    let q = |v: f64| if low { bf(v) } else { v };
    let t = |v: &[f64]| T::from_f64(DType::F64, vec![8, 4], v);
    let mut m = Tensors::new();
    m.insert("observe/in/state@0".into(), t(&x));
    m.insert("observe/out/0@0".into(), t(&x.iter().map(|v| q(*v)).collect::<Vec<_>>()));
    m.insert("physics_step/in/state@0".into(), t(&x));
    m.insert("physics_step/out/0@0".into(), t(&x.iter().map(|v| q(2.0 * v)).collect::<Vec<_>>()));
    m
}

impl Ctx {
    fn project(&self, case: &str) -> Res<P> {
        let base = self.base.join(case);
        let _ = std::fs::remove_dir_all(&base);
        let dir = base.join("proj");
        let stub = base.join("stub");
        let b = dir.join(".tfa/baseline");
        let reference = self.root.join("harness/tests/fixtures/cartpole_ppo/reference.py");
        let src = std::fs::read_to_string(&reference).unwrap_or_else(|_| "# reference\n".into());
        w(&dir.join("train.py"), &src)?;
        std::fs::copy(self.fx.join("spec.yaml"), {
            std::fs::create_dir_all(&b).map_err(|e| e.to_string())?;
            b.join("spec.yaml")
        }).map_err(|e| e.to_string())?;
        st::write(&b.join("truth/seed0.safetensors"), &truth(false, 0))?;
        st::write(&b.join("truth_lowp/seed0.safetensors"), &truth(true, 0))?;
        for s in [1u64, 2] {
            st::write(&b.join(format!("heldout/seed{s}.safetensors")), &truth(false, s))?;
        }
        let mut r = crate::util::Rng(99);
        let ret: Vec<f64> = (0..300).map(|_| 100.0 + 30.0 * (r.f64() - 0.5)).collect();
        let mut l3 = Tensors::new();
        l3.insert("ep_return".into(), T::from_f64(DType::F64, vec![300], &ret));
        st::write(&b.join("truth/l3.safetensors"), &l3)?;
        w(&b.join("truth/DONE"), "")?;
        rt::save(&b.join("horizon.json"), &rt::Horizon { seed: 0, perturb_ulp: 1, h: 5, per_name: Default::default() })?;
        rt::save(&b.join("speed.json"), &rt::Speed { steps_per_s: 1000.0, env_steps_per_s: 8000.0, step_median_us: 1000.0, env_per_step: 8, confidence: "ok".into(), ..Default::default() })?;
        copy_tree(&self.fx.join("stub"), &stub)?;
        let cd = self.fx.join("cases").join(case);
        copy_tree(&cd.join("stub"), &stub)?;
        copy_tree(&cd.join("test"), &dir.join(".tfa_test"))?;
        std::fs::create_dir_all(dir.join(".tfa_test")).map_err(|e| e.to_string())?;
        std::env::set_var("FTA_FLOW_RUN", format!("python \"{}\"", self.fx.join("fake_native.py").display()));
        std::env::set_var("FTA_PROF", self.fx.join("fake_prof.py"));
        std::env::set_var("FTA_PREFLIGHT_LOG", std::path::absolute(dir.join(".tfa_test/prof_calls.jsonl")).map_err(|e| e.to_string())?);
        std::env::set_var("FTA_FLOW_BUILD", "");
        std::env::remove_var("FTA_FLOW_LAYERS");
        std::env::remove_var("FTA_GPU_LOCK");
        std::env::remove_var("FTA_GPU_LOCK_HELD");
        Ok(P { dir, stub })
    }

    fn go(&self, p: &P, cpu: bool, max_repairs: usize, speed_repairs: usize) -> Res<(Outcome, J)> {
        let env = Env { project: p.dir.clone(), root: Some(self.root.clone()), json: false };
        let a = GoNativeArgs { entry: None, cpu, agents: format!("stub:{}", p.stub.display()), max_parallel: 4, max_repairs, speed_repairs };
        let o = crate::agent_native::run(&env, &a)?;
        Ok((o, rd(&p.dir.join(".tfa/flow.json"))))
    }
}

fn finals(flow: &J) -> usize {
    flow["measurements"].as_array().into_iter().flatten().filter(|m| m["kind"] == "final" && m["ok"] == json!(true)).count()
}

fn agents(flow: &J, role: &str) -> Vec<String> {
    flow["agents"].as_array().into_iter().flatten().filter(|a| a["role"] == role).filter_map(|a| a["key"].as_str().map(String::from)).collect()
}

fn events(flow: &J, key: &str) -> Vec<J> {
    flow["events"].as_array().into_iter().flatten().filter(|e| !e[key].is_null()).cloned().collect()
}

fn files_text(dir: &Path, out: &mut Vec<String>) {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        if e.path().is_dir() {
            files_text(&e.path(), out);
        } else if let Ok(t) = std::fs::read_to_string(e.path()) {
            out.push(t);
        }
    }
}

fn prompts(p: &P, flow: &J, role: &str, key: Option<&str>) -> Vec<String> {
    let mut v: Vec<String> = flow["agents"].as_array().into_iter().flatten()
        .filter(|a| a["role"] == role && key.is_none_or(|k| a["key"] == k))
        .filter_map(|a| a["prompt"].as_str().map(String::from)).collect();
    let mut f = vec![];
    files_text(&p.dir.join(".tfa/agents"), &mut f);
    v.extend(f.into_iter().filter(|t| t.contains(&format!("You are the {role}")) && key.is_none_or(|k| role == "planner" || t.contains(&format!("module `{k}`")) || t.contains(&format!("Your module: {k}")))));
    v
}

const NO_PROMPTS: &str = "stub agents' prompts are not recorded (expected flow.json agents[].prompt or a prompt file under .tfa/agents/)";

fn p1_speed_repairs(c: &Ctx) -> Res<V> {
    let p = c.project("p1_speed_repairs")?;
    let (_, flow) = c.go(&p, true, 0, 2)?;
    let n = finals(&flow);
    let msg = format!("{n} end measurement(s) with --speed-repairs 2 --max-repairs 0 (want 2)");
    Ok(if n >= 2 { V::Pass(msg) } else { V::Fail(msg) })
}

fn p1_noop_repair(c: &Ctx) -> Res<V> {
    let p = c.project("p1_noop_repair")?;
    let (_, flow) = c.go(&p, true, 1, 1)?;
    let reps = agents(&flow, "repair").iter().filter(|k| *k == "sim").count();
    if reps == 0 {
        return Ok(V::Fail("no speed repair was dispatched for sim".into()));
    }
    let ev = flow["events"].to_string().to_lowercase();
    let logged = ["no change", "no-op", "noop", "no_change", "unchanged"].iter().any(|k| ev.contains(k));
    let msg = format!("sim repair dispatched {reps}x, no-op logged: {logged}");
    Ok(if reps >= 2 || logged { V::Pass(msg) } else { V::Fail(format!("{msg}; a repair that left the worktree unchanged was neither re-dispatched nor logged")) })
}

fn p2_judge_replay(c: &Ctx) -> Res<V> {
    let dir = c.base.join("p2_judge_replay");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("native")).map_err(|e| e.to_string())?;
    std::fs::copy(c.fx.join("contract.yaml"), dir.join("native/contract.yaml")).map_err(|e| e.to_string())?;
    let gp = dir.join(".tfa/gap.json");
    let sha = crate::util::sha256(&std::fs::read(dir.join("native/contract.yaml")).map_err(|e| e.to_string())?);
    crate::util::write_json(&gp, &json!({
        "step_us": 1230.9, "design_us": 135.5, "ideal_us": 20.0, "x_over_design": 9.08, "contract_sha": sha,
        "kernels": [
            {"kernel": "sim_step", "module": "sim", "class": "serial-latency", "measured_us_per_step": 1100.0, "bound_us": 90.0, "gap_us": 1010.0},
            {"kernel": "observe", "module": "obs", "class": "serial-latency", "measured_us_per_step": 100.0, "bound_us": 45.5, "gap_us": 54.5}
        ]}))?;
    std::thread::sleep(std::time::Duration::from_millis(20));
    crate::util::write_json(&dir.join(".tfa/sol.json"), &json!({
        "device": {"name": "preflight-replay"}, "design_min_step_s": 44.4e-6, "ideal": {"min_step_s": 20.0e-6},
        "kernels": [{"kernel": "sim_step", "min_time_us": 30.0}, {"kernel": "observe", "min_time_us": 14.4}]}))?;
    let (d, out) = crate::judge::evaluate(&dir, &gp, false, false)?;
    let design = out["design_us"].as_f64().unwrap_or(0.0);
    let msg = format!("decision {} (design_us {design:.1}, want 44.4 from sol.json; not replan): {}", d.name(), crate::util::clip(&d.reason(), 160));
    let ok = (design - 44.4).abs() < 0.05 && !matches!(d, crate::judge::Decision::Replan { .. });
    Ok(if ok { V::Pass(msg) } else { V::Fail(msg) })
}

fn p2_revert_no_candidate(c: &Ctx) -> Res<V> {
    let p = c.project("p2_revert_no_candidate")?;
    let (_, flow) = c.go(&p, true, 1, 1)?;
    let reverts = events(&flow, "reverted_round").len();
    if reverts == 0 {
        return Ok(V::Fail(format!("setup: no round was reverted ({} end measurements)", finals(&flow))));
    }
    let rows = crate::util::read_jsonl(&p.dir.join(crate::judge::CANDIDATES)).unwrap_or_default();
    let want = finals(&flow) - reverts;
    let msg = format!("{} candidate row(s) for {} measured round(s), {reverts} reverted (want {want})", rows.len(), finals(&flow));
    Ok(if rows.len() == want { V::Pass(msg) } else { V::Fail(msg) })
}

fn p3_diagnose_numbers(c: &Ctx) -> Res<V> {
    if std::env::var("FTA_NO_CUDA").is_ok_and(|v| v == "1") {
        return Ok(V::Skip("FTA_NO_CUDA=1: the deep pass runs on the GPU path only".into()));
    }
    let p = c.project("p3_diagnose_numbers")?;
    let (_, flow) = c.go(&p, false, 1, 1)?;
    let diag = events(&flow, "judge").iter().any(|e| e["judge"]["decision"] == "diagnose");
    if !diag {
        return Ok(V::Fail("setup: the judge made no diagnose decision".into()));
    }
    let ps = prompts(&p, &flow, "repair", Some("sim"));
    if ps.is_empty() {
        return Ok(V::Fail(NO_PROMPTS.into()));
    }
    let Some(item) = ps.iter().find(|t| t.contains("Diagnose")) else {
        return Ok(V::Fail("no repair prompt for sim carries the Diagnose item".into()));
    };
    let nums: Vec<&str> = ["61.7", "73.4", "3321"].into_iter().filter(|n| item.contains(n)).collect();
    let calls = std::fs::read_to_string(p.dir.join(".tfa_test/prof_calls.jsonl")).unwrap_or_default();
    let extra = calls.lines().filter(|l| l.contains("disasm") || (l.contains("deep") && !l.contains("rounds"))).count();
    let msg = format!("Diagnose item has harness numbers {nums:?} (stall 61.7%, stage 73.4%, spill/local 3321 B); harness deep/disasm calls: {extra}");
    Ok(if !nums.is_empty() { V::Pass(msg) } else { V::Fail(msg) })
}

fn p4_revert_consistent(c: &Ctx) -> Res<V> {
    let p = c.project("p4_revert_consistent")?;
    let (_, flow) = c.go(&p, true, 1, 1)?;
    if !agents(&flow, "planner").iter().any(|k| k == "replan") {
        return Ok(V::Fail("setup: no replan after the structural audit item".into()));
    }
    if events(&flow, "reverted_round").is_empty() {
        return Ok(V::Fail(format!("setup: the slower round was not reverted ({} end measurements)", finals(&flow))));
    }
    let con = Contract::load(&p.dir.join("native/contract.yaml"))?;
    let ck: BTreeSet<String> = crate::sol::launches(&con)?.into_keys().collect();
    let sol = rd(&p.dir.join(".tfa/sol.json"));
    let sk: BTreeSet<String> = sol["kernels"].as_array().into_iter().flatten().filter_map(|k| k["kernel"].as_str().map(String::from)).collect();
    let mut bad = vec![];
    if ck != sk {
        bad.push(format!("sol.json kernels {sk:?} != contract step kernels {ck:?}"));
    }
    let hdr = std::fs::read_to_string(p.dir.join("native/gen/contract_gen.cuh")).unwrap_or_default();
    let all: BTreeSet<String> = ck.union(&sk).cloned().collect();
    for k in &all {
        if hdr.contains(k.as_str()) != ck.contains(k) {
            bad.push(format!("generated header {} `{k}`", if ck.contains(k) { "lacks" } else { "still has" }));
        }
    }
    let status = rd(&p.dir.join("native/status.json"));
    let cases: BTreeSet<String> = con.l1_cases.iter().map(|c| c.name.clone()).collect();
    for (_, m) in status["modules"].as_object().into_iter().flatten() {
        for cs in m["cases"].as_array().into_iter().flatten() {
            if cs["layer"] == "L1" && cs["name"].as_str().is_some_and(|n| !cases.contains(n)) {
                bad.push(format!("status.json has L1 case {} not in the contract", cs["name"]));
            }
        }
    }
    Ok(if bad.is_empty() { V::Pass(format!("after the revert sol.json, contract and header agree on {ck:?}")) } else { V::Fail(bad.join("; ")) })
}

fn p4_failed_replan_ends(c: &Ctx) -> Res<V> {
    let p = c.project("p4_failed_replan_ends")?;
    let (o, flow) = match c.go(&p, true, 2, 2) {
        Ok(x) => x,
        Err(e) => return Ok(V::Fail(format!("the flow aborted with an error instead of a fail verdict: {}", crate::util::clip(&e, 200)))),
    };
    let replans = agents(&flow, "planner").iter().filter(|k| *k == "replan").count();
    if replans == 0 {
        return Ok(V::Fail("setup: no replan after the structural audit item".into()));
    }
    let n = finals(&flow);
    let msg = format!("verdict {} after {replans} failed replan attempt(s), {n} end measurement(s) (want fail, 1)", o.verdict);
    Ok(if o.verdict == "fail" && n == 1 { V::Pass(msg) } else { V::Fail(msg) })
}

fn p4_change_request_folded(c: &Ctx) -> Res<V> {
    let p = c.project("p4_change_request_folded")?;
    crate::bootstrap::bootstrap(&p.dir)?;
    let env = Env { project: p.dir.clone(), root: Some(c.root.clone()), json: false };
    let r = crate::glossary::run_request(&env, "split obs into obs_norm and obs_pack", "observe cannot reach its bound as one kernel", Some("sim"), Some("observe"))?;
    let id = r.data["id"].as_str().unwrap_or("CR-1").to_string();
    let md = std::fs::read_to_string(p.dir.join(crate::native_cli::paths::SPEC_DOC)).map_err(|e| e.to_string())?;
    let folded = md.replace(&format!("{id} [open]"), &format!("{id} [rejected]"));
    w(&p.stub.join("planner/plan").join(crate::native_cli::paths::SPEC_DOC), &folded)?;
    let (o, flow) = c.go(&p, true, 0, 0)?;
    let ca: ContractCheckArgs = parse(&[]);
    let chk = crate::contract_check::run(&env, &ca)?;
    let ps = prompts(&p, &flow, "planner", None);
    let mut bad = vec![];
    if chk.verdict != "pass" {
        bad.push(format!("contract check {}: {}", chk.verdict, crate::util::clip(&chk.text, 200)));
    }
    if o.verdict == "fail" {
        bad.push(format!("run verdict fail: {}", crate::util::clip(&o.text, 200)));
    }
    if ps.is_empty() {
        bad.push(NO_PROMPTS.into());
    } else if !ps.iter().any(|t| t.contains(&id) && t.contains("split obs")) {
        bad.push(format!("no planner prompt carries open {id} (`split obs ...`) with the fold-or-reject instruction"));
    }
    Ok(if bad.is_empty() { V::Pass(format!("{id} reached the plan prompt; contract check passes after folding")) } else { V::Fail(bad.join("; ")) })
}

fn p5_backslash_route(c: &Ctx) -> Res<V> {
    let p = c.project("p5_backslash_route")?;
    std::env::set_var("FTA_FLOW_BUILD", format!("python \"{}\"", c.fx.join("fake_build.py").display()));
    let r = c.go(&p, true, 1, 0);
    std::env::set_var("FTA_FLOW_BUILD", "");
    let (_, flow) = r?;
    let reps = agents(&flow, "repair");
    let replans = agents(&flow, "planner").iter().filter(|k| *k == "replan").count();
    let msg = format!("build error `sim\\kernels\\sim_step.cu(12): error: identifier \"obs_buf\"` -> repairs {reps:?}, replans {replans} (want [\"sim\"], 0)");
    Ok(if reps == ["sim"] && replans == 0 { V::Pass(msg) } else { V::Fail(msg) })
}

fn p6_stale_gpu_lock(c: &Ctx) -> Res<V> {
    let dir = c.base.join("p6_stale_gpu_lock");
    let _ = std::fs::remove_dir_all(&dir);
    let lock = dir.join(".tfa/gpu-lock");
    std::fs::create_dir_all(&lock).map_err(|e| e.to_string())?;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut ch = std::process::Command::new(exe).arg("--version").stdout(std::process::Stdio::null()).spawn().map_err(|e| e.to_string())?;
    let pid = ch.id();
    let _ = ch.wait();
    std::fs::write(lock.join(crate::util::GPU_LOCK_OWNER), format!("{pid} {}", crate::util::now())).map_err(|e| e.to_string())?;
    std::env::set_var("FTA_GPU_LOCK", &lock);
    std::env::remove_var("FTA_GPU_LOCK_HELD");
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let g = crate::util::gpu_lock();
        let _ = tx.send(());
        drop(g);
    });
    let got = rx.recv_timeout(std::time::Duration::from_secs(5)).is_ok();
    std::env::remove_var("FTA_GPU_LOCK");
    Ok(if got { V::Pass(format!("lock held by dead pid {pid} was broken")) } else { V::Fail(format!("gpu_lock still waiting after 5 s on a lock held by dead pid {pid}")) })
}

fn literals(src: &str) -> Vec<(usize, String)> {
    let mut out = vec![];
    let b: Vec<char> = src.chars().collect();
    let (mut i, mut line) = (0usize, 1usize);
    while i < b.len() {
        let ch = b[i];
        if ch == '\n' {
            line += 1;
        }
        if ch == '/' && b.get(i + 1) == Some(&'/') {
            while i < b.len() && b[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if ch == '\'' && b.get(i + 2) == Some(&'\'') {
            i += 3;
            continue;
        }
        if ch == '"' {
            let start = line;
            let mut s = String::new();
            i += 1;
            while i < b.len() && b[i] != '"' {
                if b[i] == '\\' && i + 1 < b.len() {
                    s.push(b[i + 1]);
                    i += 2;
                    continue;
                }
                if b[i] == '\n' {
                    line += 1;
                }
                s.push(b[i]);
                i += 1;
            }
            out.push((start, s));
        }
        i += 1;
    }
    out
}

fn negated(l: &str) -> bool {
    let l = l.to_lowercase();
    ["do not", "don't", "never", "must not", "no agent", "not run", "run no", "forbidden", "blocked"].iter().any(|k| l.contains(k))
}

fn neutral(l: &str) -> bool {
    let l = l.to_lowercase();
    ["the harness", "the flow", "harness runs", "flow runs"].iter().any(|k| l.contains(k))
}

fn p7_prompt_lint(c: &Ctx) -> Res<V> {
    let sk = c.root.join("skills/training-fast-anything");
    let mut texts: Vec<(String, usize, String)> = vec![];
    let an = c.root.join("harness/src/agent_native.rs");
    let src = std::fs::read_to_string(&an).map_err(|e| format!("{}: {e}", an.display()))?;
    let src = src.split("#[cfg(test)]").next().unwrap_or("");
    for (n, s) in literals(src) {
        texts.push(("harness/src/agent_native.rs".into(), n, s));
    }
    let mut briefs: Vec<PathBuf> = vec![sk.join("interfaces.md"), sk.join("contract.md")];
    let mut roles = vec![];
    for e in std::fs::read_dir(sk.join("agents")).into_iter().flatten().flatten() {
        if e.path().extension().is_some_and(|x| x == "md") {
            roles.push(e.path());
            briefs.push(e.path());
        }
    }
    let rel = |p: &Path| p.strip_prefix(&c.root).unwrap_or(p).display().to_string().replace('\\', "/");
    for b in &briefs {
        for (i, l) in std::fs::read_to_string(b).unwrap_or_default().lines().enumerate() {
            texts.push((rel(b), i + 1, l.to_string()));
        }
    }
    let mut bad = vec![];
    for (f, n, t) in &texts {
        for tok in ["native/run", "--stage", "docs/superpowers", "fixtures/cartpole_ppo"] {
            if t.contains(tok) {
                bad.push(format!("{f}:{n} `{tok}`"));
            }
        }
        let prose = !f.ends_with(".rs") || t.split_whitespace().count() >= 10;
        if prose && t.contains("fta-prof") && !negated(t) && !neutral(t) {
            bad.push(format!("{f}:{n} fta-prof instruction to agents"));
        }
    }
    let shared: Vec<String> = [sk.join("interfaces.md"), sk.join("contract.md")].iter().flat_map(|p| std::fs::read_to_string(p).unwrap_or_default().lines().map(String::from).collect::<Vec<_>>()).collect();
    for r in &roles {
        let own: Vec<String> = std::fs::read_to_string(r).unwrap_or_default().lines().map(String::from).collect();
        let lines: Vec<&String> = own.iter().chain(shared.iter()).filter(|l| l.contains("tfa verify") && !neutral(l)).collect();
        let neg = lines.iter().find(|l| negated(l));
        let pos = lines.iter().find(|l| !negated(l));
        if let (Some(a), Some(b)) = (pos, neg) {
            bad.push(format!("{}: conflicting verify orders: `{}` vs `{}`", rel(r), crate::util::clip(a.trim(), 80), crate::util::clip(b.trim(), 80)));
        }
    }
    let msg = format!("{} finding(s) in {} prompt literals and {} briefs", bad.len(), texts.iter().filter(|t| t.0.ends_with(".rs")).count(), briefs.len());
    Ok(if bad.is_empty() { V::Pass(msg) } else { V::Fail(format!("{msg}: {}", bad.join("; "))) })
}

fn replay_dir(c: &Ctx, case: &str, contract: &Path) -> Res<PathBuf> {
    let dir = c.base.join(case);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("native")).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(dir.join(".tfa/baseline")).map_err(|e| e.to_string())?;
    std::fs::copy(contract, dir.join("native/contract.yaml")).map_err(|e| e.to_string())?;
    std::fs::copy(c.fx.join("spec.yaml"), dir.join(".tfa/baseline/spec.yaml")).map_err(|e| e.to_string())?;
    Ok(dir)
}

fn sol_at(dir: &Path) -> Res<J> {
    let env = Env { project: dir.to_path_buf(), root: None, json: false };
    let sa: crate::native_cli::SolArgs = parse(&["--gpu", "RTX 5070 Ti"]);
    crate::sol::run(&env, &sa)?;
    Ok(rd(&dir.join(".tfa/sol.json")))
}

fn q1_kart_wall_replay(c: &Ctx) -> Res<V> {
    let cd = c.fx.join("cases/q1_kart_wall_replay");
    let dir = replay_dir(c, "q1_kart_wall_replay", &cd.join("contract.yaml"))?;
    std::fs::create_dir_all(dir.join(".tfa/native")).map_err(|e| e.to_string())?;
    std::fs::copy(cd.join("resources.json"), dir.join(crate::ptxas::RESOURCES)).map_err(|e| e.to_string())?;
    let sol = sol_at(&dir)?;
    let con = Contract::load(&dir.join("native/contract.yaml"))?;
    let km = con.kernels.iter().map(|k| (k.name.clone(), k.module.clone())).collect();
    let mut g = crate::gap::analyze(&rd(&cd.join("summary.json")), &sol, &crate::sol::launches(&con)?, &km, 1.0e6);
    g["contract_sha"] = json!(crate::judge::contract_sha(&dir));
    let gp = dir.join(".tfa/gap.json");
    crate::util::write_json(&gp, &g)?;
    let row = crate::kbench::sol_kernel(&sol, "sim_step").unwrap_or(J::Null);
    let grow = g["kernels"].as_array().and_then(|a| a.iter().find(|r| r["kernel"] == "sim_step")).cloned().unwrap_or(J::Null);
    let x = grow["gap_x"].as_f64().unwrap_or(0.0);
    if !(1.0..crate::judge::SLOWDOWN_X).contains(&x) {
        return Ok(V::Fail(format!("setup: sim_step is {x:.1}x its bound (want 1-10x so rule (e) alone does not decide)")));
    }
    let (d, _) = crate::judge::evaluate(&dir, &gp, false, false)?;
    let mut bad = vec![];
    for f in ["local_ws_bytes", "l1_free_bytes", "spill_bytes"] {
        if !row[f].is_number() {
            bad.push(format!("sol.json sim_step lacks {f}"));
        }
    }
    if grow["class"] == "roofline" {
        bad.push("gap.json classes the spilling sim_step as roofline".into());
    }
    let local = matches!(&d, crate::judge::Decision::Diagnose { kernel, hypothesis } if kernel == "sim_step" && hypothesis.contains("local-memory"));
    if !local {
        bad.push(format!("decision {}: {} (want Diagnose sim_step naming local memory)", d.name(), crate::util::clip(&d.reason(), 200)));
    }
    let msg = format!("sim_step {x:.1}x its bound, class {}, decision {}: {}", grow["class"], d.name(), crate::util::clip(&d.reason(), 160));
    Ok(if bad.is_empty() { V::Pass(msg) } else { V::Fail(bad.join("; ")) })
}

fn q1_no_vacuous_stop(c: &Ctx) -> Res<V> {
    let dir = replay_dir(c, "q1_no_vacuous_stop", &c.fx.join("contract.yaml"))?;
    let gp = dir.join(".tfa/gap.json");
    crate::util::write_json(&gp, &json!({
        "step_us": 1.0e6, "design_us": 150.0, "ideal_us": 100.0, "kernel_sum_us": 20000.0, "idle_us": 940000.0, "unattributed_kernel_us": 40000.0,
        "contract_sha": crate::judge::contract_sha(&dir),
        "kernels": [
            {"kernel": "sim_step", "module": "sim", "class": "serial-latency", "measured_us_per_step": 12000.0, "bound_us": 11000.0, "gap_us": 1000.0},
            {"kernel": "observe", "module": "obs", "class": "serial-latency", "measured_us_per_step": 8000.0, "bound_us": 7500.0, "gap_us": 500.0}
        ]}))?;
    let (d, _) = crate::judge::evaluate(&dir, &gp, false, false)?;
    let msg = format!("96% idle + unattributed -> decision {}: {}", d.name(), crate::util::clip(&d.reason(), 200));
    Ok(if matches!(d, crate::judge::Decision::Diagnose { .. }) { V::Pass(msg) } else { V::Fail(msg) })
}

fn q3_worker_request_from_worktree(c: &Ctx) -> Res<V> {
    let dir = c.base.join("q3_worker_request_from_worktree").join("proj dir");
    let _ = std::fs::remove_dir_all(&dir);
    let wt = dir.join(".tfa/wt/sim");
    std::fs::create_dir_all(wt.join(".tfa")).map_err(|e| e.to_string())?;
    w(&dir.join(crate::native_cli::paths::SPEC_DOC), "# Spec\n\n## Change requests\n")?;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut out = vec![];
    for args in [vec!["contract", "request", "split sim_step", "--why", "local memory"], vec!["spec", "ask", "what is dt?"]] {
        let o = std::process::Command::new(&exe).args(&args).current_dir(&wt).env("FTA_MODULE", "sim").env_remove("FTA_ROLE").output().map_err(|e| e.to_string())?;
        out.push(format!("{}: {}", args[..2].join(" "), String::from_utf8_lossy(&o.stdout).trim()));
    }
    let spec = std::fs::read_to_string(dir.join(crate::native_cli::paths::SPEC_DOC)).unwrap_or_default();
    let mut bad = vec![];
    if !spec.contains("split sim_step") {
        bad.push("the change request is missing from the project's SPEC.md".to_string());
    }
    if !dir.join(crate::native_cli::paths::QUESTIONS).exists() {
        bad.push("the question is missing from the project's questions.jsonl".into());
    }
    for stray in [wt.join(crate::native_cli::paths::SPEC_DOC), wt.join(crate::native_cli::paths::QUESTIONS)] {
        if stray.exists() {
            bad.push(format!("written into the worktree: {}", stray.display()));
        }
    }
    Ok(if bad.is_empty() { V::Pass("change request and question from .tfa/wt/sim landed in the project".into()) } else { V::Fail(format!("{}; {}", bad.join("; "), crate::util::clip(&out.join(" | "), 300))) })
}

fn q3_replan_then_measure(c: &Ctx) -> Res<V> {
    let p = c.project("q3_replan_then_measure")?;
    let (_, flow) = c.go(&p, true, 1, 1)?;
    let mut after_replan = false;
    let mut replans = 0;
    let mut bad = vec![];
    for e in flow["events"].as_array().into_iter().flatten() {
        let a = &e["agent"];
        if a["role"] == "planner" && a["key"] == "replan" {
            after_replan = true;
            replans += 1;
        } else if a["role"] == "repair" && after_replan {
            bad.push(format!("repair {} round {} dispatched after the replan, before a measurement", a["key"], a["round"]));
        } else if e["stage"] == "measure" {
            after_replan = false;
        }
    }
    if replans == 0 {
        return Ok(V::Fail("setup: no replan after the structural audit item".into()));
    }
    Ok(if bad.is_empty() { V::Pass(format!("{replans} replan(s), each followed by a measurement before any repair")) } else { V::Fail(bad.join("; ")) })
}

fn q4_kbench_per_launch(c: &Ctx) -> Res<V> {
    let dir = replay_dir(c, "q4_kbench_per_launch", &c.fx.join("cases/q4_kbench_per_launch/contract.yaml"))?;
    let sol = sol_at(&dir)?;
    let Some(row) = crate::kbench::sol_kernel(&sol, "sim_step") else {
        return Ok(V::Fail("setup: sol.json has no sim_step row".into()));
    };
    let step_bound = row["min_time_us"].as_f64().unwrap_or(0.0);
    let one = 2.0 * step_bound / 128.0;
    let s = crate::kbench::summarize(&[one; 5], Some(&row));
    let ratio = s["ratio_vs_bound"].as_f64().unwrap_or(f64::NAN);
    let gbs = s["achieved_gbs"].as_f64().unwrap_or(f64::NAN);
    let want_gbs = row["bytes"].as_f64().unwrap_or(0.0) / 128.0 / (one * 1e-6) / 1e9;
    let msg = format!("one launch at 2x its per-launch bound -> ratio {ratio:.3} (want 2), {gbs:.1} GB/s (want {want_gbs:.1})");
    Ok(if (ratio - 2.0).abs() < 1e-6 && (gbs - want_gbs).abs() <= 1e-6 * want_gbs.max(1.0) { V::Pass(msg) } else { V::Fail(msg) })
}

fn q4_mcp_registry_sync(c: &Ctx) -> Res<V> {
    let names: Vec<&str> = crate::mcp::TOOLS.iter().map(|t| t.name).chain(["tfa_result"]).collect();
    let mut bad = crate::registry::get().problems(&names);
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    for t in crate::mcp::TOOLS {
        let o = std::process::Command::new(&exe).args(t.sub).arg("--help").current_dir(&c.base).output().map_err(|e| e.to_string())?;
        let help = String::from_utf8_lossy(&o.stdout).to_string();
        let low = help.to_lowercase();
        for (n, ty, _, _, pos) in t.params {
            let flag = format!("--{}", n.replace('_', "-"));
            let tail = *ty == "array" && (*n == "command" || *n == "args");
            let hit = if tail { low.contains("-- <") } else if *pos { low.contains(&format!("<{n}>")) || low.contains(&format!("[{n}]")) } else { help.split(|ch: char| !(ch.is_alphanumeric() || ch == '-')).any(|w| w == flag) };
            if !hit {
                bad.push(format!("{}: parameter `{n}` is not an option of `tfa {}`", t.name, t.sub.join(" ")));
            }
        }
    }
    let mut role = String::new();
    let log = c.base.join("q4_usage");
    std::fs::create_dir_all(log.join(".tfa")).map_err(|e| e.to_string())?;
    let _ = std::process::Command::new(&exe).args(["calib", "show"]).current_dir(&log).env("FTA_ROLE", "repair").output();
    for r in crate::util::read_jsonl(&log.join(".tfa/tool_usage.jsonl")).unwrap_or_default() {
        role = r["role"].as_str().unwrap_or("").to_string();
    }
    if role != "repair" {
        bad.push(format!("tool_usage.jsonl logs role `{role}` for FTA_ROLE=repair"));
    }
    let msg = format!("{} MCP tools checked against tool_registry.yaml and their CLI options", crate::mcp::TOOLS.len());
    Ok(if bad.is_empty() { V::Pass(msg) } else { V::Fail(format!("{msg}: {}", bad.join("; "))) })
}

fn dispatch(c: &Ctx, id: &str) -> Res<V> {
    match id {
        "p1_speed_repairs" => p1_speed_repairs(c),
        "p1_noop_repair" => p1_noop_repair(c),
        "p2_judge_replay" => p2_judge_replay(c),
        "p2_revert_no_candidate" => p2_revert_no_candidate(c),
        "p3_diagnose_numbers" => p3_diagnose_numbers(c),
        "p4_revert_consistent" => p4_revert_consistent(c),
        "p4_failed_replan_ends" => p4_failed_replan_ends(c),
        "p4_change_request_folded" => p4_change_request_folded(c),
        "p5_backslash_route" => p5_backslash_route(c),
        "p6_stale_gpu_lock" => p6_stale_gpu_lock(c),
        "p7_prompt_lint" => p7_prompt_lint(c),
        "q1_kart_wall_replay" => q1_kart_wall_replay(c),
        "q1_no_vacuous_stop" => q1_no_vacuous_stop(c),
        "q3_worker_request_from_worktree" => q3_worker_request_from_worktree(c),
        "q3_replan_then_measure" => q3_replan_then_measure(c),
        "q4_kbench_per_launch" => q4_kbench_per_launch(c),
        "q4_mcp_registry_sync" => q4_mcp_registry_sync(c),
        _ => Err(format!("unknown case {id}")),
    }
}

pub fn run(env: &Env, a: &PreflightArgs) -> Res<Outcome> {
    let root = std::path::absolute(env.plugin_root()?).map_err(|e| e.to_string())?;
    let fx = root.join("harness/tests/fixtures/preflight");
    if !fx.join("stub").exists() {
        return Ok(Outcome::fail(&format!("no preflight fixtures at {}", fx.display()), "run from a training-fast-anything checkout (--root)"));
    }
    let sel: Vec<&(&str, &str, &str)> = CASES.iter().filter(|c| a.only.as_deref().is_none_or(|o| c.0 == o || c.0.starts_with(o))).collect();
    if sel.is_empty() {
        return Ok(Outcome::fail(&format!("no case matches {}", a.only.clone().unwrap_or_default()), &format!("cases: {}", CASES.iter().map(|c| c.0).collect::<Vec<_>>().join(", "))));
    }
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
    let base = std::env::temp_dir().join(format!("tfa_preflight_{}_{stamp}", std::process::id()));
    std::fs::create_dir_all(&base).map_err(|e| e.to_string())?;
    std::env::set_var("FTA_DATA_DIR", base.join("data"));
    let ctx = Ctx { root, fx, base: base.clone() };
    let mut rows = vec![];
    let mut lines = vec![];
    let mut failed = 0;
    for (id, group, what) in sel {
        let t0 = std::time::Instant::now();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dispatch(&ctx, id)));
        let v = match r {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => V::Fail(format!("error: {e}")),
            Err(p) => V::Fail(format!("panic: {}", p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default())),
        };
        let (verdict, reason) = match v {
            V::Pass(s) => ("pass", s),
            V::Fail(s) => {
                failed += 1;
                ("fail", s)
            }
            V::Skip(s) => ("skip", s),
        };
        lines.push(format!("{} {id} [{group}] {}", verdict.to_uppercase(), reason));
        rows.push(json!({"id": id, "group": group, "what": what, "verdict": verdict, "reason": reason, "secs": t0.elapsed().as_secs_f64()}));
    }
    std::env::remove_var("FTA_DATA_DIR");
    if failed == 0 && !a.keep {
        let _ = std::fs::remove_dir_all(&base);
    } else {
        lines.push(format!("work dir: {}", base.display()));
    }
    let verdict = if failed == 0 { "pass" } else { "fail" };
    lines.push(format!("preflight: {} case(s), {failed} failing", rows.len()));
    Ok(Outcome::new(verdict, json!({"cases": rows, "failed": failed, "work_dir": base.display().to_string()}), lines.join("\n")))
}
