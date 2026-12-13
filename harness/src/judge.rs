use crate::native_cli::{paths, Env};
use crate::util::Outcome;
use crate::util::Res;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as J};
use std::collections::BTreeMap;
use std::path::Path;

pub const DESIGN_GAP_X: f64 = 2.0;
pub const REPAIR_COVER: f64 = 0.70;
pub const KERNEL_STUCK_X: f64 = 3.0;
pub const MIN_STEP_GAIN: f64 = 0.03;
pub const STALL_ROUNDS: usize = 2;
pub const PREDICTION_MISS_X: f64 = 2.0;
pub const SLOWDOWN_X: f64 = 10.0;
pub const STOP_IDEAL_X: f64 = 1.2;
pub const SHARE_MIN: f64 = 0.05;
pub const ROOFLINE_MAX_X: f64 = 2.0;
pub const IDLE_MAX: f64 = 0.20;
pub const CLOCK_UNCERT_MAX_PCT: f64 = 5.0;
pub const BRANCH_EFF_MIN: f64 = 80.0;
pub const WARP_EXEC_MIN: f64 = 60.0;
pub const REPLAY_ERROR_MAX_PCT: f64 = 10.0;
pub const LOOP_LAUNCHES_MIN: f64 = 8.0;
pub const DEFAULT_L1_BYTES: f64 = 128.0 * 1024.0;
pub const CANDIDATES: &str = ".tfa/candidates.jsonl";
pub const JUDGE_OUT: &str = ".tfa/judge.json";
pub const BLOCKERS: &str = ".tfa/blockers.jsonl";

#[derive(clap::Args, Debug, Clone)]
#[command(about = "`tfa judge` — CR-4 decision from the end measurement (.tfa/gap.json, .tfa/sol.json, .tfa/candidates.jsonl); writes .tfa/judge.json and appends .tfa/candidates.jsonl")]
pub struct JudgeArgs {
    #[arg(long, default_value = ".tfa/gap.json")]
    pub gap: std::path::PathBuf,
    #[arg(long, help = "evaluate without appending to .tfa/candidates.jsonl")]
    pub dry_run: bool,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum Decision {
    Replan { reason: String, kernels: Vec<String> },
    Repair { kernels: Vec<String>, reason: String },
    ReturnToPlanner { kernel: String, reason: String },
    FixCostModel { kernels: Vec<String>, reason: String },
    Diagnose { kernel: String, hypothesis: String },
    Stop { reason: String },
    Remeasure { reason: String },
}

impl Decision {
    pub fn name(&self) -> &'static str {
        match self {
            Decision::Replan { .. } => "replan",
            Decision::Repair { .. } => "repair",
            Decision::ReturnToPlanner { .. } => "return_to_planner",
            Decision::FixCostModel { .. } => "fix_cost_model",
            Decision::Diagnose { .. } => "diagnose",
            Decision::Stop { .. } => "stop",
            Decision::Remeasure { .. } => "remeasure",
        }
    }
    pub fn next(&self) -> Vec<String> {
        match self {
            Decision::Diagnose { kernel, .. } => vec![
                format!("fta-prof run --mode deep -- native/run   (stage share and stalls of {kernel})"),
                "fta-prof check --tool racecheck -- native/run   (memory and race faults)".into(),
                "tfa native resources   (registers, spills)".into(),
            ],
            Decision::Repair { kernels, .. } => vec![format!("tfa card audit   (repair items for {})", kernels.join(", ")), "read expected_gain_us per kernel in .tfa/gap.json   (rank repairs by fta-prof expected gain)".into()],
            Decision::Replan { .. } => vec!["tfa onto search \"<bottleneck>\"   (fusion, layout or algorithm options)".into(), "tfa contract check".into(), "tfa sol".into()],
            Decision::ReturnToPlanner { kernel, .. } => vec![format!("tfa onto search \"{kernel}\"   (another algorithm from the menu)"), "tfa sol".into()],
            Decision::FixCostModel { .. } => vec!["tfa sol   (prints calibrated predictions)".into()],
            Decision::Stop { .. } => vec!["tfa report".into()],
            Decision::Remeasure { .. } => vec!["repeat the end measurement".into()],
        }
    }
    pub fn reason(&self) -> String {
        match self {
            Decision::Replan { reason, .. } | Decision::Repair { reason, .. } | Decision::ReturnToPlanner { reason, .. } | Decision::FixCostModel { reason, .. } | Decision::Stop { reason } | Decision::Remeasure { reason } => reason.clone(),
            Decision::Diagnose { kernel, hypothesis } => format!("{kernel}: {hypothesis}"),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Kernel {
    pub name: String,
    pub module: String,
    pub class: String,
    pub measured_us: f64,
    pub bound_us: f64,
    pub predicted_us: Option<f64>,
    pub local_ws_bytes: Option<f64>,
    pub l1_free_bytes: Option<f64>,
    pub spill_bytes: Option<f64>,
    pub l2_roundtrip_bound_us: Option<f64>,
    pub waves: Option<f64>,
    pub tail_pct: Option<f64>,
    pub blocker: Option<String>,
    pub dram_ratio: Option<f64>,
    pub warp_exec_pct: Option<f64>,
    pub branch_eff_pct: Option<f64>,
    pub achieved_tflops: Option<f64>,
    pub slowest_phase: Option<String>,
    pub launches_per_step: Option<f64>,
}

#[derive(Debug, Clone, Default)]
pub struct Input {
    pub step_us: f64,
    pub ideal_us: f64,
    pub design_us: f64,
    pub predicted_step_us: Option<f64>,
    pub l1_bytes: f64,
    pub idle_us: f64,
    pub unattributed_us: f64,
    pub copy_only_pct: f64,
    pub clock_uncert_pct: Option<f64>,
    pub replay_error_pct: Option<f64>,
    pub unexplained_pct: Option<f64>,
    pub unexplained_where: String,
    pub largest_idle_gap: String,
    pub kernels: Vec<Kernel>,
    pub history_step_us: Vec<f64>,
    pub model_fixed: bool,
}

fn fx(a: f64, b: f64) -> f64 {
    if b > 0.0 { a / b } else { 0.0 }
}

fn gap(k: &Kernel) -> f64 {
    (k.measured_us - k.bound_us).max(0.0)
}

fn l1_free(k: &Kernel, i: &Input) -> f64 {
    k.l1_free_bytes.unwrap_or(i.l1_bytes)
}

fn dram_excess(k: &Kernel) -> bool {
    k.dram_ratio.is_some_and(|r| r > crate::gap::DRAM_EXCESS_X)
}

fn divergent(k: &Kernel) -> bool {
    k.branch_eff_pct.is_some_and(|b| b < BRANCH_EFF_MIN) || k.warp_exec_pct.is_some_and(|w| w < WARP_EXEC_MIN)
}

fn thrashes(k: &Kernel, i: &Input) -> bool {
    k.local_ws_bytes.is_some_and(|ws| ws > l1_free(k, i))
}

pub fn roofline(k: &Kernel) -> bool {
    k.class == "roofline" && k.spill_bytes.unwrap_or(0.0) <= 0.0 && fx(k.measured_us, k.bound_us) <= ROOFLINE_MAX_X
}

fn path_note(i: &Input) -> String {
    let mut s = String::new();
    if let Some(u) = i.unexplained_pct.filter(|u| *u > 0.0) {
        s += &format!("; critical path {u:.0}% unexplained device gap{}", if i.unexplained_where.is_empty() { String::new() } else { format!(" at {}", i.unexplained_where) });
    }
    if !i.largest_idle_gap.is_empty() {
        s += &format!("; largest idle gap {}", i.largest_idle_gap);
    }
    if let Some(r) = i.replay_error_pct.filter(|r| *r > REPLAY_ERROR_MAX_PCT) {
        s += &format!("; graph replay error {r:.0}% (critical path not trusted)");
    }
    s
}

fn phase_note(k: &Kernel) -> String {
    k.slowest_phase.as_ref().map(|p| format!("; {} slowest phase {p}", k.name)).unwrap_or_default()
}

pub fn decide(i: &Input) -> Decision {
    let step = i.step_us;
    if let Some(u) = i.clock_uncert_pct.filter(|u| *u > CLOCK_UNCERT_MAX_PCT) {
        return Decision::Remeasure { reason: format!("clock-sync uncertainty {u:.1}% of the step is above {CLOCK_UNCERT_MAX_PCT}%: repeat the measurement, do not judge it") };
    }
    if i.ideal_us > 0.0 && step > 0.0 && step <= STOP_IDEAL_X * i.ideal_us {
        return Decision::Stop { reason: format!("(f) step {step:.1} us <= {STOP_IDEAL_X}x ideal bound {:.1} us", i.ideal_us) };
    }
    let dx = fx(i.design_us, i.ideal_us);
    if dx > DESIGN_GAP_X && step <= DESIGN_GAP_X * i.design_us {
        let mut ks: Vec<&Kernel> = i.kernels.iter().filter(|k| k.bound_us > 0.0).collect();
        ks.sort_by(|a, b| b.bound_us.total_cmp(&a.bound_us));
        return Decision::Replan {
            reason: format!("(a) design gap: design bound {:.1} us is {dx:.2}x the ideal bound {:.1} us (> {DESIGN_GAP_X}x); the contract itself is wrong: change fusion, layout or algorithm", i.design_us, i.ideal_us),
            kernels: ks.iter().take(3).map(|k| k.name.clone()).collect(),
        };
    }
    let measured: Vec<&Kernel> = i.kernels.iter().filter(|k| k.measured_us > 0.0).collect();
    let total: f64 = if step > 0.0 { step } else { measured.iter().map(|k| k.measured_us).sum() };
    let big: Vec<&Kernel> = measured.iter().copied().filter(|k| fx(k.measured_us, total) > SHARE_MIN).collect();
    let mut looped: Vec<&Kernel> = big.iter().copied().filter(|k| k.blocker.is_none() && k.launches_per_step.is_some_and(|l| l >= LOOP_LAUNCHES_MIN) && k.waves.is_some_and(|w| w < 1.0) && fx(k.measured_us, k.bound_us) > DESIGN_GAP_X).collect();
    looped.sort_by(|a, b| gap(b).total_cmp(&gap(a)));
    if let Some(k) = looped.first() {
        return Decision::Replan {
            reason: format!("(g) {} launches {:.0} times per step at {:.2} waves and takes {:.1} us ({:.1}x its design bound {:.1} us): the launches, not the work, set its time. Fuse the repeat into one launch (`loop: <dim>` on the kernel, the repeat dropped) so state and read-only weights stay in shared memory or registers across iterations (P4, B3, P6)",
                k.name, k.launches_per_step.unwrap_or(0.0), k.waves.unwrap_or(0.0), k.measured_us, fx(k.measured_us, k.bound_us), k.bound_us),
            kernels: vec![k.name.clone()],
        };
    }
    let mut slow: Vec<&Kernel> = measured.iter().copied().filter(|k| k.blocker.is_none() && (fx(k.measured_us, k.bound_us) > SLOWDOWN_X || big.contains(k) && (thrashes(k, i) || dram_excess(k) || divergent(k)))).collect();
    slow.sort_by(|a, b| gap(b).total_cmp(&gap(a)));
    if let Some(k) = slow.first() {
        let x = fx(k.measured_us, k.bound_us);
        let hypothesis = match k.local_ws_bytes {
            Some(ws) if thrashes(k, i) => format!("(e) local-memory thrashing: measured {:.1} us is {x:.1}x the design bound {:.1} us; local working set {:.0} KiB exceeds free L1 {:.0} KiB{}{}",
                k.measured_us, k.bound_us, ws / 1024.0, l1_free(k, i) / 1024.0, k.spill_bytes.filter(|b| *b > 0.0).map(|b| format!(", {b:.0} B spilled per thread")).unwrap_or_default(),
                k.l2_roundtrip_bound_us.map(|b| format!(", L2 round-trip bound {b:.1} us")).unwrap_or_default()),
            _ if dram_excess(k) => format!("(e) global memory traffic: measured DRAM bytes are {:.1}x the bytes needed (dram_ratio above {}); measured {:.1} us vs design bound {:.1} us: load once into shared memory or registers and reuse (B1, B3)",
                k.dram_ratio.unwrap_or(0.0), crate::gap::DRAM_EXCESS_X, k.measured_us, k.bound_us),
            _ if divergent(k) => format!("(e) warp divergence: branch_eff_pct {} and warp_exec_pct {} (below {BRANCH_EFF_MIN}/{WARP_EXEC_MIN}); measured {:.1} us vs design bound {:.1} us: make branches uniform per warp (B8)",
                k.branch_eff_pct.map(|b| format!("{b:.0}")).unwrap_or("-".into()), k.warp_exec_pct.map(|w| format!("{w:.0}")).unwrap_or("-".into()), k.measured_us, k.bound_us),
            _ => format!("(e) measured {:.1} us is {x:.1}x the design bound {:.1} us (> {SLOWDOWN_X}x){}{}{}", k.measured_us, k.bound_us,
                k.achieved_tflops.map(|t| format!(", {t:.2} TFLOPS achieved")).unwrap_or_default(),
                k.waves.map(|w| format!(", {w:.2} waves")).unwrap_or_default(), k.tail_pct.map(|t| format!(", tail {t:.0}%")).unwrap_or_default()),
        };
        let hypothesis = hypothesis + &phase_note(k);
        return Decision::Diagnose { kernel: k.name.clone(), hypothesis };
    }
    if !i.model_fixed {
        let mut miss: Vec<(&Kernel, f64)> = measured.iter().filter_map(|k| {
            let p = k.predicted_us.filter(|p| *p > 0.0)?;
            let x = (k.measured_us / p).max(p / k.measured_us);
            (x > PREDICTION_MISS_X).then_some((*k, x))
        }).collect();
        miss.sort_by(|a, b| b.1.total_cmp(&a.1));
        if !miss.is_empty() {
            return Decision::FixCostModel {
                reason: format!("(d) prediction miss > {PREDICTION_MISS_X}x: {}", miss.iter().map(|(k, x)| format!("{} {x:.1}x", k.name)).collect::<Vec<_>>().join(", ")),
                kernels: miss.iter().map(|(k, _)| k.name.clone()).collect(),
            };
        }
    }
    if !i.history_step_us.is_empty() {
        let mut stuck: Vec<&Kernel> = measured.iter().copied().filter(|k| fx(k.measured_us, k.bound_us) > KERNEL_STUCK_X && k.blocker.is_none()).collect();
        stuck.sort_by(|a, b| gap(b).total_cmp(&gap(a)));
        if let Some(k) = stuck.first() {
            return Decision::ReturnToPlanner { kernel: k.name.clone(), reason: format!("(c) {} measured {:.1} us is {:.1}x its design bound {:.1} us after a repair round (> {KERNEL_STUCK_X}x): pick another algorithm from the menu",
                k.name, k.measured_us, fx(k.measured_us, k.bound_us), k.bound_us) };
        }
        let mut seq = i.history_step_us.clone();
        seq.push(step);
        if seq.len() > STALL_ROUNDS {
            let tail = &seq[seq.len() - STALL_ROUNDS - 1..];
            let gains: Vec<f64> = tail.windows(2).map(|w| fx(w[0] - w[1], w[0])).collect();
            if gains.iter().all(|g| *g < MIN_STEP_GAIN) {
                let k = measured.iter().max_by(|a, b| gap(a).total_cmp(&gap(b))).map(|k| k.name.clone()).unwrap_or_default();
                return Decision::ReturnToPlanner { kernel: k, reason: format!("(c) {STALL_ROUNDS} rounds under {:.0}% step gain ({}): pick another algorithm from the menu",
                    MIN_STEP_GAIN * 100.0, gains.iter().map(|g| format!("{:.1}%", g * 100.0)).collect::<Vec<_>>().join(", ")) };
            }
        }
    }
    if step > 0.0 && i.copy_only_pct > crate::gap::COPY_EXPOSED_PCT {
        return Decision::Diagnose { kernel: "step".into(), hypothesis: format!("(e) copies not overlapped with kernels take {:.1}% of the step (above {}%): move copies off the step loop or onto a second stream under compute (B2, B9)",
            i.copy_only_pct, crate::gap::COPY_EXPOSED_PCT) };
    }
    let lost = i.idle_us + i.unattributed_us;
    if step > 0.0 && lost > IDLE_MAX * step {
        return Decision::Diagnose { kernel: "step".into(), hypothesis: format!("(e) {:.0}% of the {step:.1} us step is GPU idle ({:.1} us) or in kernels outside the contract ({:.1} us), above {:.0}%: host syncs, copies, launch gaps or unnamed kernels",
            100.0 * lost / step, i.idle_us, i.unattributed_us, IDLE_MAX * 100.0) + &path_note(i) };
    }
    if !big.is_empty() && big.iter().all(|k| roofline(k) || k.blocker.is_some()) {
        return Decision::Stop { reason: format!("(f) every kernel above {:.0}% of the step is roofline-bound or has a logged blocker", SHARE_MIN * 100.0) };
    }
    let mut ranked: Vec<&Kernel> = measured.iter().copied().filter(|k| gap(k) > 0.0 && k.blocker.is_none()).collect();
    ranked.sort_by(|a, b| b.measured_us.total_cmp(&a.measured_us));
    let total_gap: f64 = ranked.iter().map(|k| gap(k)).sum();
    let mut picked = vec![];
    let mut cov = 0.0;
    for k in &ranked {
        if total_gap > 0.0 && cov >= REPAIR_COVER * total_gap {
            break;
        }
        cov += gap(k);
        picked.push(k.name.clone());
    }
    if picked.is_empty() {
        return Decision::Stop { reason: "(f) no implementation gap left a repair can act on".into() };
    }
    let phases: String = ranked.iter().filter(|k| picked.contains(&k.name)).map(|k| phase_note(k)).collect();
    Decision::Repair { reason: format!("(b) implementation gap {total_gap:.1} us; {} kernels ranked by step-time share cover {:.0}%{phases}", picked.len(), 100.0 * fx(cov, total_gap)), kernels: picked }
}

fn per_kernel<'a>(v: &'a J, k: &str) -> &'a J {
    if let Some(a) = v["kernels"].as_array() {
        if let Some(x) = a.iter().find(|x| x["kernel"].as_str() == Some(k) || x["name"].as_str() == Some(k)) {
            return x;
        }
    }
    let o = &v["kernels"][k];
    if o.is_object() { o } else { &v[k] }
}

pub fn input_from(gap: &J, sol: &J, resources: &J, blockers: &BTreeMap<String, String>, history: &[f64]) -> Input {
    let l1 = resources["l1_bytes"].as_f64().or(sol["device"]["l1_bytes"].as_f64()).unwrap_or(DEFAULT_L1_BYTES);
    let mut kernels = vec![];
    for r in gap["kernels"].as_array().into_iter().flatten() {
        let name = r["kernel"].as_str().unwrap_or("").to_string();
        let s = per_kernel(sol, &name);
        let res = per_kernel(resources, &name);
        let f = |key: &str| s[key].as_f64().or(res[key].as_f64());
        kernels.push(Kernel {
            module: r["module"].as_str().unwrap_or("").to_string(),
            class: r["class"].as_str().unwrap_or("").to_string(),
            measured_us: r["measured_us_per_step"].as_f64().unwrap_or(0.0),
            bound_us: s["min_time_us"].as_f64().or(r["bound_us"].as_f64()).unwrap_or(0.0),
            predicted_us: s["predicted_us"].as_f64(),
            local_ws_bytes: f("local_ws_bytes"),
            l1_free_bytes: f("l1_free_bytes"),
            spill_bytes: f("spill_bytes").or(r["spill"].as_str().map(|_| 1.0)),
            l2_roundtrip_bound_us: f("l2_roundtrip_bound_us"),
            waves: f("waves").or(r["waves"].as_f64()),
            tail_pct: f("tail_pct"),
            blocker: blockers.get(&name).cloned(),
            dram_ratio: r["dram_ratio"].as_f64(),
            warp_exec_pct: r["warp_exec_pct"].as_f64(),
            branch_eff_pct: r["branch_eff_pct"].as_f64(),
            achieved_tflops: r["achieved_tflops"].as_f64(),
            slowest_phase: crate::gap::slowest_phase(r),
            launches_per_step: r["launches_per_step"].as_f64().or(s["launches_per_step"].as_f64()),
            name,
        });
    }
    Input {
        step_us: gap["step_us"].as_f64().unwrap_or(0.0),
        ideal_us: sol["ideal"]["min_step_s"].as_f64().map(|s| s * 1e6).filter(|x| *x > 0.0).or(gap["ideal_us"].as_f64()).unwrap_or(0.0),
        design_us: sol["design_min_step_s"].as_f64().map(|s| s * 1e6).filter(|x| *x > 0.0).or(gap["design_us"].as_f64()).unwrap_or(0.0),
        predicted_step_us: sol["predicted_step_us"].as_f64(),
        l1_bytes: l1,
        idle_us: gap["idle_us"].as_f64().unwrap_or(0.0),
        unattributed_us: gap["unattributed_kernel_us"].as_f64().unwrap_or(0.0),
        copy_only_pct: gap["step"]["copy_only_pct"].as_f64().unwrap_or(0.0),
        clock_uncert_pct: gap["step"]["clock_uncert_pct"].as_f64(),
        replay_error_pct: gap["step"]["critical_path"]["replay_error_pct"].as_f64(),
        unexplained_pct: gap["step"]["critical_path"]["unexplained_pct"].as_f64(),
        unexplained_where: gap["step"]["critical_path"]["unexplained_where"].as_array().into_iter().flatten().take(2)
            .map(|p| format!("{} ({:.1} us/step)", p["name"].as_str().unwrap_or(""), p["us_per_step"].as_f64().unwrap_or(0.0))).collect::<Vec<_>>().join(", "),
        largest_idle_gap: gap["step"]["idle_gaps"].as_array().and_then(|a| a.first()).map(|g| format!("{:.1} us at +{:.1} us after {}", g["dur_us"].as_f64().unwrap_or(0.0), g["start_us"].as_f64().unwrap_or(0.0), g["prev_api"].as_str().unwrap_or("-"))).unwrap_or_default(),
        kernels,
        history_step_us: history.to_vec(),
        model_fixed: false,
    }
}

fn rd(p: &Path) -> J {
    std::fs::read_to_string(p).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(J::Null)
}

pub fn history(project: &Path) -> Vec<J> {
    crate::util::read_jsonl(&project.join(CANDIDATES)).unwrap_or_default()
}

pub fn same_run(row: &J, gap: &J) -> bool {
    let key = |v: &J, k: &str| v[k].as_str().unwrap_or("").to_string();
    key(row, "run_id") == key(gap, "run_id") && key(row, "contract_sha") == key(gap, "contract_sha")
}

pub fn contract_sha(project: &Path) -> String {
    std::fs::read(project.join(paths::CONTRACT)).map(|b| crate::util::sha256(&b)).unwrap_or_default()
}

pub fn blockers(project: &Path) -> BTreeMap<String, String> {
    crate::util::read_jsonl(&project.join(BLOCKERS)).unwrap_or_default().into_iter()
        .filter(|b| b["confirmed"].as_bool() == Some(true))
        .filter_map(|b| Some((b["kernel"].as_str()?.to_string(), b["reason"].as_str().unwrap_or("blocker").to_string()))).collect()
}

pub fn evaluate(project: &Path, gap_path: &Path, model_fixed: bool, append: bool) -> Res<(Decision, J)> {
    let gap = rd(gap_path);
    if gap["kernels"].as_array().is_none() {
        return Err(format!("{}: no end measurement (run the end measurement and gap analysis first)", gap_path.display()));
    }
    let now_sha = contract_sha(project);
    if let Some(g) = gap["contract_sha"].as_str().filter(|g| !g.is_empty() && *g != now_sha) {
        return Err(format!("{}: measured contract {} but native/contract.yaml is now {}; measure the current contract first", gap_path.display(), crate::util::clip(g, 12), crate::util::clip(&now_sha, 12)));
    }
    let sol = rd(&project.join(paths::SOL));
    let resources = rd(&project.join(".tfa/native/resources.json"));
    let hist: Vec<J> = history(project).into_iter().filter(|h| same_run(h, &gap)).collect();
    let round = gap["round"].as_u64();
    let seen = round.is_some() && hist.iter().any(|h| h["round"].as_u64() == round);
    let prior: Vec<&J> = hist.iter().filter(|h| round.is_none() || h["round"].as_u64() != round).collect();
    let steps: Vec<f64> = prior.iter().filter_map(|h| h["measured_us"].as_f64()).collect();
    let mut input = input_from(&gap, &sol, &resources, &blockers(project), &steps);
    input.model_fixed = model_fixed;
    let d = decide(&input);
    let parent = prior.last().and_then(|h| h["id"].as_u64());
    let id = history(project).len() as u64;
    let line = json!({"id": id, "parent": parent, "run_id": gap["run_id"], "contract_sha": gap["contract_sha"], "round": gap["round"],
        "predicted_us": input.predicted_step_us, "measured_us": input.step_us, "decision": d.name(), "reason": d.reason()});
    if append && !seen {
        crate::util::append_jsonl(&project.join(CANDIDATES), &line)?;
    }
    let mut out = serde_json::to_value(&d).map_err(|e| e.to_string())?;
    out["candidate"] = line;
    out["appended"] = json!(append && !seen);
    out["next"] = json!(d.next());
    out["step_us"] = json!(input.step_us);
    out["ideal_us"] = json!(input.ideal_us);
    out["design_us"] = json!(input.design_us);
    out["peak_live_bytes"] = gap["step"]["peak_live_bytes"].clone();
    out["idle_gaps"] = gap["step"]["idle_gaps"].clone();
    crate::util::write_json(&project.join(JUDGE_OUT), &out)?;
    Ok((d, out))
}

pub fn run(env: &Env, a: &JudgeArgs) -> Res<Outcome> {
    let (_, out) = evaluate(&env.project, &env.path(&a.gap), false, !a.dry_run)?;
    let text = serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?;
    Ok(Outcome::info(out, text))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn k(name: &str, measured: f64, bound: f64) -> Kernel {
        Kernel { name: name.into(), module: "sim".into(), class: "serial-latency".into(), measured_us: measured, bound_us: bound, ..Default::default() }
    }
    fn base(ks: Vec<Kernel>) -> Input {
        let step = ks.iter().map(|k| k.measured_us).sum();
        Input { step_us: step, ideal_us: 10.0, design_us: 15.0, l1_bytes: DEFAULT_L1_BYTES, kernels: ks, ..Default::default() }
    }

    #[test]
    fn rule_a_design_gap_replans() {
        let mut i = base(vec![k("a", 50.0, 25.0)]);
        i.design_us = 25.0;
        assert!(matches!(decide(&i), Decision::Replan { ref kernels, .. } if kernels == &vec!["a".to_string()]));
    }

    #[test]
    fn rule_b_repairs_top_share_until_70pct_of_gap() {
        let i = base(vec![k("a", 40.0, 30.0), k("b", 30.0, 10.0), k("c", 20.0, 18.0), k("d", 10.0, 5.0)]);
        match decide(&i) {
            Decision::Repair { kernels, .. } => assert_eq!(kernels, vec!["a", "b"]),
            d => panic!("{d:?}"),
        }
    }

    #[test]
    fn rule_c_stuck_kernel_after_a_round() {
        let mut i = base(vec![k("a", 40.0, 10.0), k("b", 20.0, 19.0)]);
        assert!(matches!(decide(&i), Decision::Repair { .. }));
        i.history_step_us = vec![80.0];
        assert!(matches!(decide(&i), Decision::ReturnToPlanner { ref kernel, .. } if kernel == "a"));
    }

    #[test]
    fn rule_c_two_rounds_under_3pct() {
        let mut i = base(vec![k("a", 25.0, 10.0), k("b", 20.0, 19.0)]);
        i.history_step_us = vec![46.0, 45.5];
        assert!(matches!(decide(&i), Decision::ReturnToPlanner { ref kernel, .. } if kernel == "a"));
        i.history_step_us = vec![60.0, 45.5];
        assert!(matches!(decide(&i), Decision::Repair { .. }));
    }

    #[test]
    fn rule_d_prediction_miss_fixes_model_first() {
        let mut i = base(vec![k("a", 25.0, 10.0)]);
        i.kernels[0].predicted_us = Some(11.0);
        assert!(matches!(decide(&i), Decision::FixCostModel { ref kernels, .. } if kernels == &vec!["a".to_string()]));
        i.model_fixed = true;
        assert!(matches!(decide(&i), Decision::Repair { .. }));
        i.model_fixed = false;
        i.kernels[0].predicted_us = Some(20.0);
        assert!(matches!(decide(&i), Decision::Repair { .. }));
    }

    #[test]
    fn rule_e_slowdown_diagnoses_thrashing() {
        let mut i = base(vec![k("a", 120.0, 10.0), k("b", 20.0, 19.0)]);
        match decide(&i) {
            Decision::Diagnose { kernel, hypothesis } => { assert_eq!(kernel, "a"); assert!(!hypothesis.contains("thrashing")); }
            d => panic!("{d:?}"),
        }
        i.kernels[0].local_ws_bytes = Some(512.0 * 1024.0);
        match decide(&i) {
            Decision::Diagnose { hypothesis, .. } => assert!(hypothesis.contains("local-memory thrashing")),
            d => panic!("{d:?}"),
        }
        let n = decide(&i).next();
        assert!(n.iter().any(|x| x.starts_with("fta-prof run --mode deep")) && n.iter().any(|x| x.starts_with("fta-prof check")));
    }

    #[test]
    fn rule_f_stops_near_ideal() {
        let i = base(vec![k("a", 11.0, 10.0)]);
        assert!(matches!(decide(&i), Decision::Stop { .. }));
    }

    #[test]
    fn rule_f_stops_when_big_kernels_roofline_or_blocked() {
        let mut i = base(vec![k("a", 30.0, 15.0), k("b", 20.0, 15.0), k("c", 1.0, 0.5)]);
        i.kernels[0].class = "roofline".into();
        i.kernels[1].blocker = Some("needs a new algorithm".into());
        assert!(matches!(decide(&i), Decision::Stop { .. }));
        i.kernels[1].blocker = None;
        assert!(matches!(decide(&i), Decision::Repair { .. }));
    }

    #[test]
    fn input_reads_optional_fields_and_logs_candidates() {
        let d = std::env::temp_dir().join(format!("fta-judge-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join(".tfa/native")).unwrap();
        let gap = json!({"step_us": 100.0, "ideal_us": 10.0, "design_us": 15.0, "kernels": [
            {"kernel": "a", "module": "sim", "class": "serial-latency", "measured_us_per_step": 60.0, "bound_us": 10.0},
            {"kernel": "b", "module": "algo", "class": "serial-latency", "measured_us_per_step": 40.0, "bound_us": 5.0}]});
        std::fs::write(d.join(".tfa/gap.json"), gap.to_string()).unwrap();
        std::fs::write(d.join(".tfa/sol.json"), json!({"predicted_step_us": 90.0, "kernels": [{"kernel": "a", "min_time_us": 10.0, "predicted_us": 50.0}, {"kernel": "b", "min_time_us": 5.0, "predicted_us": 30.0, "waves": 0.2}]}).to_string()).unwrap();
        std::fs::write(d.join(".tfa/native/resources.json"), json!({"l1_bytes": 1024.0, "kernels": {"b": {"local_ws_bytes": 512.0}}}).to_string()).unwrap();
        let (dec, out) = evaluate(&d, &d.join(".tfa/gap.json"), false, true).unwrap();
        assert!(matches!(dec, Decision::Repair { .. }));
        assert_eq!(out["decision"], "repair");
        assert!(out["next"][0].as_str().unwrap().starts_with("tfa card audit"));
        let (_, out2) = evaluate(&d, &d.join(".tfa/gap.json"), false, true).unwrap();
        assert_eq!(out2["candidate"]["parent"], 0);
        assert!(d.join(JUDGE_OUT).exists());
        let i = input_from(&gap, &rd(&d.join(".tfa/sol.json")), &rd(&d.join(".tfa/native/resources.json")), &BTreeMap::new(), &[]);
        assert_eq!(i.kernels[1].local_ws_bytes, Some(512.0));
        assert_eq!(i.kernels[1].waves, Some(0.2));
        assert_eq!(i.l1_bytes, 1024.0);
        assert_eq!(history(&d).len(), 2);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn many_small_launches_replan_into_a_loop() {
        let mut env = k("env_step", 844.5, 68.0);
        env.launches_per_step = Some(128.0);
        env.waves = Some(0.014);
        let mut i = base(vec![env, k("ppo_grad", 300.0, 100.0)]);
        i.step_us = 1493.4;
        i.design_us = 104.2;
        i.ideal_us = 19.8;
        let d = decide(&i);
        assert!(matches!(&d, Decision::Replan { kernels, reason } if kernels == &vec!["env_step".to_string()] && reason.contains("loop:")), "{d:?}");
    }

    #[test]
    fn replay_cartpole_h1_is_not_replan() {
        let mut i = base(vec![k("policy_bwd", 700.0, 10.0), k("sim_step", 400.0, 20.0)]);
        i.step_us = 1230.9;
        i.design_us = 44.4;
        i.ideal_us = 20.0;
        let d = decide(&i);
        assert!(matches!(d, Decision::Diagnose { .. } | Decision::Repair { .. }), "{d:?}");
    }

    #[test]
    fn input_prefers_current_sol_over_frozen_gap() {
        let gap = json!({"step_us": 1230.9, "design_us": 135.5, "ideal_us": 20.0, "kernels": [{"kernel": "a", "measured_us_per_step": 50.0, "bound_us": 30.0}]});
        let sol = json!({"design_min_step_s": 44.4e-6, "ideal": {"min_step_s": 20.0e-6}, "kernels": [{"kernel": "a", "min_time_us": 12.0}]});
        let i = input_from(&gap, &sol, &J::Null, &BTreeMap::new(), &[]);
        assert!((i.design_us - 44.4).abs() < 1e-9);
        assert_eq!(i.kernels[0].bound_us, 12.0);
    }

    fn project(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("fta-judge-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("native")).unwrap();
        std::fs::write(d.join("native/contract.yaml"), "dims: {}\n").unwrap();
        std::fs::create_dir_all(d.join(".tfa")).unwrap();
        std::fs::write(d.join(".tfa/sol.json"), "{}").unwrap();
        d
    }

    fn gap_for(d: &Path, run: &str, round: u64, step: f64) -> std::path::PathBuf {
        let g = json!({"run_id": run, "round": round, "contract_sha": contract_sha(d), "step_us": step, "ideal_us": 10.0, "design_us": 15.0,
            "kernels": [{"kernel": "a", "module": "sim", "class": "serial-latency", "measured_us_per_step": step, "bound_us": 10.0}]});
        let p = d.join(format!(".tfa/gap_r{round}.json"));
        std::fs::write(&p, g.to_string()).unwrap();
        p
    }

    #[test]
    fn revert_does_not_append_a_candidate() {
        let d = project("revert");
        let g0 = gap_for(&d, "run1", 0, 25.0);
        evaluate(&d, &g0, false, true).unwrap();
        let (_, out) = evaluate(&d, &g0, false, true).unwrap();
        assert_eq!(out["appended"], false);
        assert_eq!(history(&d).len(), 1);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn history_is_filtered_by_run_and_contract() {
        let d = project("runs");
        evaluate(&d, &gap_for(&d, "old", 0, 25.0), false, true).unwrap();
        evaluate(&d, &gap_for(&d, "old", 1, 24.9), false, true).unwrap();
        let (dec, out) = evaluate(&d, &gap_for(&d, "new", 0, 25.0), false, true).unwrap();
        assert!(matches!(dec, Decision::Repair { .. }), "{dec:?}");
        assert!(out["candidate"]["parent"].is_null());
        std::fs::write(d.join("native/contract.yaml"), "dims: {n: 1}\n").unwrap();
        assert!(evaluate(&d, &d.join(".tfa/gap_r0.json"), false, true).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn unconfirmed_blockers_do_not_count() {
        let d = project("block");
        crate::util::append_jsonl(&d.join(BLOCKERS), &json!({"kernel": "a", "reason": "agent says so"})).unwrap();
        assert!(blockers(&d).is_empty());
        crate::util::append_jsonl(&d.join(BLOCKERS), &json!({"kernel": "a", "reason": "spills", "confirmed": true})).unwrap();
        assert_eq!(blockers(&d).len(), 1);
        let _ = std::fs::remove_dir_all(&d);
    }
}
