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
    ("p1_same_failure_stops", "P1", "a verify failure identical to every digit after two repair rounds ends the run naming the harness as the suspect"),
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
    ("q5_glossary_check", "Q5", "a coined term, one word with two meanings and a field gone from code fail; standard and code names pass"),
    ("q5_glossary_slice", "Q5", "the role/module glossary slice carries one-line terms with definitions under 2 KB"),
    ("q5_glossary_learn", "Q5", "glossary learn lists project terms recurring in 2 projects"),
    ("q5_glossary_coined_planner", "Q5", "a planner-written coined term fails spec check and contract check, so the plan loop gives it back"),
    ("b1_dram_ratio_diagnose", "B1", "a big kernel moving 3x the DRAM bytes it needs goes to Diagnose naming global memory traffic"),
    ("b2_transfer_end_check", "B2", "host-device copies inside the measured loop above the declared export fail the end check; setup and result copies do not count"),
    ("b2_host_copy_lint", "B2", "native lint flags host copies in a step function or slot .cu file and passes the clean module"),
    ("b4_shared_barrier_lint", "B4", "native lint flags shared memory read after a write without __syncthreads() and passes the barrier version"),
    ("b6_replan_numbers", "B6", "every agent prompt starts with the GPU basics and the replan item carries the harness's why-slow numbers"),
    ("b8_divergence_diagnose", "B8", "a big kernel with branch efficiency 40% from the deep pass goes to Diagnose naming warp divergence"),
    ("b9_copy_overlap_diagnose", "B9", "copies not overlapped with kernels above 5% of the step (fta-prof copy_only_pct) go to Diagnose naming B2/B9"),
    ("m1_clock_uncert_remeasure", "CR-36", "a measurement whose clock-sync uncertainty is above 5% of the step is repeated, not judged"),
    ("m1_idle_from_fta_prof", "CR-36", "gap idle time is fta-prof's gpu_idle_pct and the judge names the unexplained critical-path gap and the largest idle gap"),
    ("m1_phase_times", "CR-38", "two phases timed inside one kernel give two phase times in gap.json"),
    ("m1_phase_skeleton", "CR-38", "contract phases wrap each phase of the slot skeleton in region macros with a host region hook; bad phase names fail contract check"),
    ("m1_phase_decision", "CR-38", "the Diagnose decision and the repair item name the slowest phase of the kernel"),
    ("m2_end_checks_two_launches", "CR-37", "end checks read the end-measurement job (two launches) and launch the program no more; unequal outputs fail determinism"),
    ("r1_run_report", "CR-40", "a stub run writes .tfa/final/report.html with the speed table, a kernel diff row, a flame section and a judge decision"),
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

fn p1_same_failure_stops(c: &Ctx) -> Res<V> {
    let p = c.project("p1_same_failure_stops")?;
    for (dir, low) in [("truth", false), ("truth_lowp", true)] {
        let mut t = truth(low, 0);
        let bad: Vec<f64> = t["observe/out/0@0"].to_f64().iter().map(|v| v + 1.0).collect();
        t.insert("observe/out/0@0".into(), T::from_f64(DType::F64, vec![8, 4], &bad));
        st::write(&p.dir.join(format!(".tfa/baseline/{dir}/seed0.safetensors")), &t)?;
    }
    let (_, flow) = c.go(&p, true, 5, 0)?;
    let same = events(&flow, "same_failure").len();
    let reps = agents(&flow, "repair").len();
    let msg = format!("same_failure events {same}, repairs {reps} (max 5)");
    Ok(if same == 1 && reps < 5 { V::Pass(msg) } else { V::Fail(msg) })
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
    let (d, out) = crate::judge::evaluate(&dir, &gp, false)?;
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
    let folded = md.lines().filter(|l| !l.contains(&format!("{id} [open]"))).collect::<Vec<_>>().join("\n");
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
    let (d, _) = crate::judge::evaluate(&dir, &gp, false)?;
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
    let (d, _) = crate::judge::evaluate(&dir, &gp, false)?;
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
    let _ = std::process::Command::new(&exe).args(["job", "status"]).current_dir(&log).env("FTA_ROLE", "repair").output();
    for r in crate::util::read_jsonl(&log.join(".tfa/tool_usage.jsonl")).unwrap_or_default() {
        role = r["role"].as_str().unwrap_or("").to_string();
    }
    if role != "repair" {
        bad.push(format!("tool_usage.jsonl logs role `{role}` for FTA_ROLE=repair"));
    }
    let msg = format!("{} MCP tools checked against tool_registry.yaml and their CLI options", crate::mcp::TOOLS.len());
    Ok(if bad.is_empty() { V::Pass(msg) } else { V::Fail(format!("{msg}: {}", bad.join("; "))) })
}

fn b1_dram_ratio_diagnose(c: &Ctx) -> Res<V> {
    let cd = c.fx.join("cases/b1_dram_ratio_diagnose");
    let dir = replay_dir(c, "b1_dram_ratio_diagnose", &c.fx.join("contract.yaml"))?;
    let sol = rd(&cd.join("sol.json"));
    crate::util::write_json(&dir.join(".tfa/sol.json"), &sol)?;
    let con = Contract::load(&dir.join("native/contract.yaml"))?;
    let km = con.kernels.iter().map(|k| (k.name.clone(), k.module.clone())).collect();
    let mut g = crate::gap::analyze(&rd(&cd.join("summary.json")), &sol, &crate::sol::launches(&con)?, &km, 700.0);
    g["contract_sha"] = json!(crate::judge::contract_sha(&dir));
    let gp = dir.join(".tfa/gap.json");
    crate::util::write_json(&gp, &g)?;
    let row = g["kernels"].as_array().and_then(|a| a.iter().find(|r| r["kernel"] == "sim_step")).cloned().unwrap_or(J::Null);
    let ratio = row["dram_ratio"].as_f64().unwrap_or(0.0);
    let (d, _) = crate::judge::evaluate(&dir, &gp, false)?;
    let ok = (ratio - 3.0).abs() < 1e-6 && matches!(&d, crate::judge::Decision::Diagnose { kernel, hypothesis } if kernel == "sim_step" && hypothesis.contains("dram_ratio"));
    let msg = format!("sim_step dram_ratio {ratio:.2} (want 3), decision {}: {}", d.name(), crate::util::clip(&d.reason(), 160));
    Ok(if ok { V::Pass(msg) } else { V::Fail(msg) })
}

fn b2_transfer_end_check(c: &Ctx) -> Res<V> {
    let ses = rd(&c.fx.join("cases/b2_transfer_end_check/session.json"));
    let bytes = crate::gap::loop_transfer_bytes(ses["gpu"].as_array().map(|a| a.as_slice()).unwrap_or(&[])).unwrap_or(0.0);
    let summary = json!({"kernels_all": ses["kernels"], "transfers": {"bytes_in_loop": bytes}, "graphs": {"eager_launches_per_step": 0.0}, "breakdown_pct": {"host_sync_pct": 0.0}});
    let sol = json!({"kernels": [{"kernel": "sim_step", "min_time_us": 100.0}]});
    let l: std::collections::BTreeMap<String, f64> = [("sim_step".to_string(), 1.0)].into();
    let g = crate::gap::analyze(&summary, &sol, &l, &Default::default(), 700.0);
    let per = g["step"]["host_transfer_bytes_per_step"].as_f64().unwrap_or(-1.0);
    let none = crate::gap::transfer_check(&g, None);
    let declared = crate::gap::transfer_check(&g, Some(1024));
    let msg = format!("{per:.0} B/step in the loop (want 512: 10 x 4096 B over 100 steps, setup and result copies excluded); export 0 -> {}, export 1024 -> {}",
        if none.is_some() { "fail" } else { "pass" }, if declared.is_some() { "fail" } else { "pass" });
    Ok(if (per - 512.0).abs() < 1.0 && none.is_some() && declared.is_none() { V::Pass(msg) } else { V::Fail(msg) })
}

fn lint_pair(c: &Ctx, case: &str, rule: &str) -> Res<V> {
    let cd = c.fx.join("cases").join(case);
    let bad = crate::native_lint::lint(&cd.join("bad"), &[], None);
    let good = crate::native_lint::lint(&cd.join("good"), &[], None);
    let hits: Vec<String> = bad.hits.iter().filter(|h| h.rule == rule).map(|h| format!("{}:{}", h.file, h.line)).collect();
    let false_hits: Vec<String> = good.hits.iter().map(|h| format!("{} {}:{}", h.rule, h.file, h.line)).collect();
    let msg = format!("{rule} on bad: {hits:?}; findings on good: {false_hits:?}");
    Ok(if !hits.is_empty() && false_hits.is_empty() { V::Pass(msg) } else { V::Fail(msg) })
}

fn b2_host_copy_lint(c: &Ctx) -> Res<V> {
    let v = lint_pair(c, "b2_host_copy_lint", "host-copy-in-step")?;
    let bad = crate::native_lint::lint(&c.fx.join("cases/b2_host_copy_lint/bad"), &[], None);
    let files: BTreeSet<String> = bad.hits.iter().filter(|h| h.rule == "host-copy-in-step").map(|h| h.file.clone()).collect();
    Ok(match v {
        V::Pass(m) if files.len() == 2 => V::Pass(m),
        V::Pass(m) | V::Fail(m) | V::Skip(m) => V::Fail(format!("{m} (want one hit in sim/src/lib.rs and one in sim/kernels/sim_step.cu)")),
    })
}

fn b4_shared_barrier_lint(c: &Ctx) -> Res<V> {
    lint_pair(c, "b4_shared_barrier_lint", "shared-no-barrier")
}

fn b6_replan_numbers(c: &Ctx) -> Res<V> {
    let p = c.project("b6_replan_numbers")?;
    let (_, flow) = c.go(&p, true, 1, 1)?;
    let mut all = vec![];
    files_text(&p.dir.join(".tfa/agents"), &mut all);
    let ps: Vec<&String> = all.iter().filter(|t| t.contains("You are the ")).collect();
    if ps.is_empty() {
        return Ok(V::Fail(NO_PROMPTS.into()));
    }
    let mut bad = vec![];
    let no_basics = ps.iter().filter(|t| !t.starts_with("GPU basics:\nB1 ")).count();
    if no_basics > 0 {
        bad.push(format!("{no_basics} of {} prompts do not start with the GPU basics", ps.len()));
    }
    let replans = prompts(&p, &flow, "planner", None).into_iter().filter(|t| t.contains("Re-split the contract")).collect::<Vec<_>>();
    if replans.is_empty() {
        bad.push("setup: no replan prompt".into());
    } else if !replans.iter().any(|t| t.contains("- why `") && t.contains("us/step vs bound")) {
        bad.push("the replan prompt carries no harness why-slow line (measured us/step vs bound)".into());
    }
    Ok(if bad.is_empty() { V::Pass(format!("{} prompts start with the GPU basics; the replan item carries why-slow numbers", ps.len())) } else { V::Fail(bad.join("; ")) })
}

fn judge_case(c: &Ctx, case: &str, summary: &J, step_us: f64) -> Res<(J, crate::judge::Decision)> {
    let dir = replay_dir(c, case, &c.fx.join("contract.yaml"))?;
    let sol = rd(&c.fx.join("cases/b1_dram_ratio_diagnose/sol.json"));
    crate::util::write_json(&dir.join(".tfa/sol.json"), &sol)?;
    let con = Contract::load(&dir.join("native/contract.yaml"))?;
    let km = con.kernels.iter().map(|k| (k.name.clone(), k.module.clone())).collect();
    let mut g = crate::gap::analyze(summary, &sol, &crate::sol::launches(&con)?, &km, step_us);
    g["contract_sha"] = json!(crate::judge::contract_sha(&dir));
    let gp = dir.join(".tfa/gap.json");
    crate::util::write_json(&gp, &g)?;
    let (d, _) = crate::judge::evaluate(&dir, &gp, false)?;
    Ok((g, d))
}

fn b8_divergence_diagnose(c: &Ctx) -> Res<V> {
    let (_, d) = judge_case(c, "b8_divergence_diagnose", &rd(&c.fx.join("cases/b8_divergence_diagnose/summary.json")), 700.0)?;
    let ok = matches!(&d, crate::judge::Decision::Diagnose { kernel, hypothesis } if kernel == "sim_step" && hypothesis.contains("B8"));
    let msg = format!("decision {}: {}", d.name(), crate::util::clip(&d.reason(), 200));
    Ok(if ok { V::Pass(msg) } else { V::Fail(msg) })
}

fn b9_copy_overlap_diagnose(c: &Ctx) -> Res<V> {
    let (g, d) = judge_case(c, "b9_copy_overlap_diagnose", &rd(&c.fx.join("cases/b9_copy_overlap_diagnose/summary.json")), 700.0)?;
    let ok = g["step"]["copy_only_pct"] == json!(12.0) && matches!(&d, crate::judge::Decision::Diagnose { kernel, hypothesis } if kernel == "step" && hypothesis.contains("B9"));
    let msg = format!("decision {}: {}", d.name(), crate::util::clip(&d.reason(), 200));
    Ok(if ok { V::Pass(msg) } else { V::Fail(msg) })
}

fn m1_clock_uncert_remeasure(c: &Ctx) -> Res<V> {
    let mut s = rd(&c.fx.join("cases/b8_divergence_diagnose/summary.json"));
    s["clock"] = json!({"uncert_pct_of_step": 8.0});
    let (_, d) = judge_case(c, "m1_clock_uncert_remeasure", &s, 700.0)?;
    let msg = format!("decision {}: {}", d.name(), crate::util::clip(&d.reason(), 200));
    Ok(if matches!(d, crate::judge::Decision::Remeasure { .. }) { V::Pass(msg) } else { V::Fail(msg) })
}

fn m1_idle_from_fta_prof(c: &Ctx) -> Res<V> {
    let mut s = rd(&c.fx.join("cases/b9_copy_overlap_diagnose/summary.json"));
    s["breakdown_pct"] = json!({"host_sync_pct": 0.0, "gpu_idle_pct": 40.0, "copy_only_pct": 0.0});
    s["critical_path"] = json!({"replay_error_pct": 2.0, "by_kind_pct": {"gap": 35.0, "kernel": 65.0}, "top": [{"kind": "gap", "name": "unexplained device gap", "us_per_step": 245.0, "pct": 35.0}]});
    s["idle_gaps"] = json!([{"start_us": 120.0, "dur_us": 250.0, "prev_api": "cudaStreamSynchronize", "apis": []}]);
    let (g, d) = judge_case(c, "m1_idle_from_fta_prof", &s, 700.0)?;
    let idle = g["idle_us"].as_f64().unwrap_or(0.0);
    let ok = (idle - 280.0).abs() < 1e-6 && matches!(&d, crate::judge::Decision::Diagnose { kernel, hypothesis } if kernel == "step" && hypothesis.contains("unexplained device gap") && hypothesis.contains("cudaStreamSynchronize"));
    let msg = format!("idle {idle:.1} us (want 280 = 40% of 700), decision {}: {}", d.name(), crate::util::clip(&d.reason(), 240));
    Ok(if ok { V::Pass(msg) } else { V::Fail(msg) })
}

fn m1_phase_times(c: &Ctx) -> Res<V> {
    let (g, _) = judge_case(c, "m1_phase_times", &rd(&c.fx.join("cases/m1_phase_times/summary.json")), 700.0)?;
    let row = g["kernels"].as_array().and_then(|a| a.iter().find(|r| r["kernel"] == "sim_step")).cloned().unwrap_or(J::Null);
    let ph: Vec<String> = row["phases"].as_array().into_iter().flatten().map(|p| format!("{} {}", p["phase"].as_str().unwrap_or(""), p["us_per_step"])).collect();
    let msg = format!("sim_step time map {ph:?}");
    Ok(if ph.len() == 3 && ph[2].starts_with(crate::gap::OUTSIDE_PHASES) && crate::gap::why_slow(&row).contains("integrate") { V::Pass(msg) } else { V::Fail(msg) })
}

fn m1_phase_skeleton(c: &Ctx) -> Res<V> {
    let mut con = Contract::load(&c.fx.join("contract.yaml"))?;
    let Some(k) = con.kernels.iter_mut().find(|k| k.launch.kind == crate::contract_types::LaunchKind::Kernel) else { return Ok(V::Skip("fixture contract has no kernel launch".into())) };
    k.phases = vec!["load".into(), "integrate".into()];
    let name = k.name.clone();
    let module = k.module.clone();
    let menus = crate::codegen::Menus::default();
    let files = crate::codegen::generate(&con, &crate::codegen::Ctx { menus: &menus, sol: None, env_dim: "n_env" })?;
    let slot = files.iter().find(|f| f.slot && f.path.ends_with(&format!("kernels/{name}.cu"))).map(|f| f.content.clone()).unwrap_or_default();
    let lib = files.iter().find(|f| f.path.ends_with("src/lib.rs") && f.content.contains(&format!("fta_launch_{}", crate::codegen::ident(&name)))).map(|f| f.content.clone()).unwrap_or_default();
    let header = files.iter().any(|f| f.path == "gen/fta_region.cuh" && f.content.contains("#ifdef FTA_REGIONS"));
    let wrapped = ["load", "integrate"].iter().all(|p| slot.contains(&format!("FTA_REGION_BEGIN({p});")) && slot.contains(&format!("FTA_REGION_END({p}, "))) && slot.contains("FTA_REGION_COMMIT();") && slot.contains("fta_region_init(");
    let hooked = lib.contains(&format!("fn fta_region_{}(flush: i32)", crate::codegen::ident(&name))) && files.iter().any(|f| f.path == "app/src/slots_gen.rs" && f.content.contains(&format!("fta_{}::region(flush)", crate::codegen::ident(&module))));
    let mut bad = con.clone();
    if let Some(k) = bad.kernels.iter_mut().find(|k| k.name == name) {
        k.phases = vec!["load".into(), "load".into(), "2x".into()];
    }
    let vocab = crate::placement_types::Vocab::load(&c.root.join(crate::native_cli::paths::VOCAB))?;
    let probs = crate::contract_check::check(&bad, None, &vocab, &Default::default());
    let caught = probs.iter().filter(|p| p.rule == "phase").count();
    let msg = format!("kernel {name}: header {header}, phases wrapped {wrapped}, region hook {hooked}, bad phases caught {caught} (want 2)");
    Ok(if header && wrapped && hooked && caught == 2 { V::Pass(msg) } else { V::Fail(msg) })
}

fn m1_phase_decision(c: &Ctx) -> Res<V> {
    let mut s = rd(&c.fx.join("cases/b8_divergence_diagnose/summary.json"));
    s["regions"] = rd(&c.fx.join("cases/m1_phase_times/summary.json"))["regions"].clone();
    let (g, d) = judge_case(c, "m1_phase_decision", &s, 700.0)?;
    let items = crate::gap::items(&g).into_values().collect::<Vec<_>>().join("\n");
    let named = |t: &str| t.contains("slowest phase `integrate`");
    let ok = matches!(&d, crate::judge::Decision::Diagnose { kernel, hypothesis } if kernel == "sim_step" && named(hypothesis)) && named(&items);
    let msg = format!("decision {}: {}; repair item names it {}", d.name(), crate::util::clip(&d.reason(), 240), named(&items));
    Ok(if ok { V::Pass(msg) } else { V::Fail(msg) })
}

fn m2_end_checks_two_launches(c: &Ctx) -> Res<V> {
    let dir = replay_dir(c, "m2_end_checks_two_launches", &c.fx.join("contract.yaml"))?;
    let count = dir.join("launches.txt");
    w(&dir.join("native/run.cmd"), &format!("@echo launch>> \"{}\"\r\n@exit /b 1\r\n", count.display()))?;
    w(&dir.join("native/run"), &format!("#!/bin/sh\necho launch >> '{}'\nexit 1\n", count.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(dir.join("native/run"), std::fs::Permissions::from_mode(0o755));
    }
    let job = dir.join(crate::determinism::JOB_DIR);
    std::fs::create_dir_all(&job).map_err(|e| e.to_string())?;
    for e in std::fs::read_dir(c.fx.join("cases/m2_end_checks_two_launches/job")).map_err(|e| e.to_string())?.flatten() {
        std::fs::copy(e.path(), job.join(e.file_name())).map_err(|e| e.to_string())?;
    }
    let env = Env { project: dir.clone(), root: None, json: true };
    let verdicts = |env: &Env| -> std::collections::BTreeMap<String, String> { crate::agent_native::end_checks(env).into_iter().map(|(n, r)| (n.to_string(), r.map(|o| o.verdict).unwrap_or_else(|e| format!("error {e}")))).collect() };
    let first = verdicts(&env);
    w(&job.join("outputs_200.txt"), "seed 0 steps 1000 bytes 4096 fnv1a 00000000cafef00d\n")?;
    let second = verdicts(&env);
    let launches = std::fs::read_to_string(&count).unwrap_or_default().lines().count();
    let ok = launches == 0 && first.get("determinism").map(String::as_str) == Some("pass") && first.get("graph-check").map(String::as_str) == Some("pass") && second.get("determinism").map(String::as_str) == Some("fail");
    let msg = format!("program launches by end checks {launches} (want 0; the job's 2 launches are the end measurement); equal outputs {first:?}; unequal outputs {second:?}");
    Ok(if ok { V::Pass(msg) } else { V::Fail(msg) })
}

fn q5_glossary_check(_c: &Ctx) -> Res<V> {
    let t = |s: &str| crate::glossary::parse_terms(&[s])[0].clone();
    let terms: Vec<(String, crate::glossary::Term)> = ["**Warp**: 32 threads.", "**Kernel slot**: a generated file.", "**Gizmo**: coined.", "**Spill**: registers moved (`spill_gone_bytes`).", "**L1 test**: check.", "**L1 cache**: cache."]
        .iter().map(|s| ("G".to_string(), t(s))).collect();
    let p = crate::glossary::check_terms(&terms, "kernel_slot l1 test l1 cache", &["warp".to_string(), "spill".to_string()]);
    let got: Vec<&str> = p.iter().map(|p| p.term.as_str()).collect();
    Ok(if got == ["Gizmo", "Spill", "L1 cache"] { V::Pass("Gizmo coined, Spill field gone, L1 two meanings; Warp and Kernel slot pass".into()) } else { V::Fail(format!("{got:?}")) })
}

fn q5_glossary_slice(c: &Ctx) -> Res<V> {
    let p = c.base.join("q5_glossary_slice");
    w(&p.join("SPEC.md"), "# S\n\n## Glossary\n\n**Env step**: one physics tick of the sim module.\n")?;
    let s = crate::glossary::glossary_slice_in(Some(&c.root), Some(&p), "worker", "sim");
    let ok = s.len() <= crate::glossary::SLICE_MAX && s.contains("- Env step: one physics tick") && s.lines().count() > 3;
    Ok(if ok { V::Pass(format!("{} bytes, {} terms", s.len(), s.lines().count() - 1)) } else { V::Fail(format!("slice {} bytes: {}", s.len(), crate::util::clip(&s, 200))) })
}

fn q5_glossary_learn(c: &Ctx) -> Res<V> {
    let d = c.base.join("q5_glossary_learn");
    for (n, g) in [("a", "**Lane**: one env.\n**Horizon**: steps."), ("b", "**lane**: one env."), ("c", "**Solo**: x.")] {
        w(&d.join(n).join("SPEC.md"), &format!("## Glossary\n\n{g}\n"))?;
    }
    let r = crate::glossary::recurring(&[d.join("a"), d.join("b"), d.join("c")]);
    Ok(if r == [("Lane".to_string(), 2)] { V::Pass("Lane recurs in 2 projects".into()) } else { V::Fail(format!("{r:?}")) })
}

fn q5_glossary_coined_planner(c: &Ctx) -> Res<V> {
    let p = c.project("q5_glossary_coined_planner")?;
    let word = format!("{}{}", "Zorb", "quixel");
    let spec = p.dir.join(crate::native_cli::paths::SPEC_DOC);
    let md = std::fs::read_to_string(&spec).unwrap_or_else(|_| crate::glossary::SPEC_SKELETON.to_string());
    std::fs::write(&spec, crate::glossary::append_to_section(&md, "Glossary", &format!("**{word}**: the planner's own word for a batch of envs."))).map_err(|e| e.to_string())?;
    let sc = crate::spec_check::residue(&p.dir, &std::fs::read_to_string(&spec).unwrap_or_default(), Some(&c.root));
    let in_spec = sc.iter().any(|l| l.contains(&word));
    let cc = crate::contract_check::project_glossary_findings(&p.dir, &c.root);
    let ok = in_spec && cc.iter().any(|l| l.contains(&word));
    Ok(if ok { V::Pass("a coined word fails spec check and contract check (the plan loop re-dispatches the planner on a failing contract check)".into()) } else { V::Fail(format!("spec check {in_spec}, contract check {cc:?}")) })
}

fn r1_run_report(c: &Ctx) -> Res<V> {
    let p = c.project("r1_run_report")?;
    crate::util::write_json(&p.dir.join(".tfa/baseline/prof/summary.json"), &json!({"steps": {"median_us": 1000.0}, "breakdown_pct": {"gpu_idle_pct": 50.0},
        "kernels_all": [{"name": "sim_step_kernel(float*)", "calls": 100, "total_us": 80000.0}]}))?;
    let (_, flow) = c.go(&p, true, 0, 1)?;
    let html = std::fs::read_to_string(p.dir.join(crate::report_html::REPORT_HTML)).unwrap_or_default();
    let speed = html.contains("<table class=\"speed\">") && html.contains("<td>원본(CPU)</td><td>8000.0</td>");
    let kernel = html.contains("<tr class=\"krow\"><td>sim_step_kernel(float*)</td>");
    let flame = html.contains("id=\"flame\"") && html.contains("<div class=\"flame\"><svg");
    let judged = !events(&flow, "judge").is_empty();
    let decision = html.split("<td class=\"decision\">").skip(1).any(|t| !t.starts_with("판정 없음"));
    let external = html.contains("src=\"http") || html.contains("href=\"http") || html.contains("<link ") || html.contains("<script src");
    let msg = format!("report.html {} bytes: speed table {speed}, kernel diff row {kernel}, flame {flame}, judge decision {decision} (flow judged {judged}), external assets {external}", html.len());
    Ok(if speed && kernel && flame && decision && !external { V::Pass(msg) } else { V::Fail(msg) })
}

fn dispatch(c: &Ctx, id: &str) -> Res<V> {
    match id {
        "p1_speed_repairs" => p1_speed_repairs(c),
        "p1_noop_repair" => p1_noop_repair(c),
        "p1_same_failure_stops" => p1_same_failure_stops(c),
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
        "q5_glossary_check" => q5_glossary_check(c),
        "q5_glossary_slice" => q5_glossary_slice(c),
        "q5_glossary_learn" => q5_glossary_learn(c),
        "q5_glossary_coined_planner" => q5_glossary_coined_planner(c),
        "b1_dram_ratio_diagnose" => b1_dram_ratio_diagnose(c),
        "b2_transfer_end_check" => b2_transfer_end_check(c),
        "b2_host_copy_lint" => b2_host_copy_lint(c),
        "b4_shared_barrier_lint" => b4_shared_barrier_lint(c),
        "b6_replan_numbers" => b6_replan_numbers(c),
        "b8_divergence_diagnose" => b8_divergence_diagnose(c),
        "b9_copy_overlap_diagnose" => b9_copy_overlap_diagnose(c),
        "m1_clock_uncert_remeasure" => m1_clock_uncert_remeasure(c),
        "m1_idle_from_fta_prof" => m1_idle_from_fta_prof(c),
        "m1_phase_times" => m1_phase_times(c),
        "m1_phase_skeleton" => m1_phase_skeleton(c),
        "m1_phase_decision" => m1_phase_decision(c),
        "m2_end_checks_two_launches" => m2_end_checks_two_launches(c),
        "r1_run_report" => r1_run_report(c),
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
