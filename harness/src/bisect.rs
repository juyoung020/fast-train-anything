//! `tfa bisect` — Task F2. Interface: skills/training-fast-anything/interfaces.md.
//!
//! `--flags`: delta-debugging over the contract's `FTA_OFF` flags (halves first, then single flags):
//! the smallest set of flags that, left on, still fails. "Fastest passing" = turn off only those.
//! `--modules`: oracle mixing — modules not under test replay recorded boundary tensors
//! (`FTA_REPLAY_MODULES`); the smallest set of modules that, run natively, still fails.
//! Every trial is a `tfa verify --run` that never writes `native/status.json`.
use crate::contract_types::{Contract, FlagClass};
use crate::native_cli::{paths, BisectArgs, Env, VerifyArgs};
use crate::result_types::{self as rt, BisectReport, Trial};
use crate::unit::Outcome;
use crate::util::Res;
use serde_json::Value as J;
use std::path::PathBuf;

/// Delta debugging (ddmin, complement-only): `fails(active)` runs a trial with exactly `active`
/// enabled. Precondition: `fails(all)`. Returns a 1-minimal failing subset.
pub fn ddmin(all: &[String], fails: &mut dyn FnMut(&[String]) -> Res<bool>) -> Res<Vec<String>> {
    let mut active: Vec<String> = all.to_vec();
    let mut chunk = active.len().div_ceil(2).max(1);
    loop {
        let mut reduced = false;
        let mut i = 0;
        while i < active.len() && active.len() > 1 {
            let end = (i + chunk).min(active.len());
            let trial: Vec<String> = active[..i].iter().chain(active[end..].iter()).cloned().collect();
            if !trial.is_empty() && fails(&trial)? {
                active = trial;
                reduced = true;
            } else {
                i = end;
            }
        }
        if chunk == 1 && !reduced {
            break;
        }
        if !reduced {
            chunk = chunk.div_ceil(2).max(1);
            if chunk == 1 && active.len() == 1 {
                break;
            }
        }
    }
    Ok(active)
}

/// Generic search used by `run` (trial = verify) and by train-eq (trial = training run).
/// `trial(flags_off, replay) -> pass`.
pub fn search(by: &str, cands: &[String], trial: &mut dyn FnMut(&[String], &[String]) -> Res<bool>) -> Res<BisectReport> {
    let mut tried: Vec<Trial> = vec![];
    let mut t = |active: &[String], tried: &mut Vec<Trial>| -> Res<bool> {
        // flags: active = flags on -> off = the rest; modules: active = modules native -> replay = the rest
        let rest: Vec<String> = cands.iter().filter(|c| !active.contains(c)).cloned().collect();
        let (off, rep) = if by == "flags" { (rest, vec![]) } else { (vec![], rest) };
        if let Some(tr) = tried.iter().find(|x| x.flags_off == off && x.replay == rep) {
            return Ok(tr.verdict == "pass");
        }
        let pass = trial(&off, &rep)?;
        tried.push(Trial { flags_off: off, replay: rep, verdict: if pass { "pass" } else { "fail" }.into() });
        Ok(pass)
    };
    let mut rep = BisectReport { by: by.into(), ..Default::default() };
    if t(cands, &mut tried)? {
        rep.verdict = "clean".into();
        rep.fastest_passing_flags_off = Some(vec![]);
        rep.tried = tried;
        return Ok(rep);
    }
    if cands.is_empty() || !t(&[], &mut tried)? {
        rep.verdict = "unresolved".into();
        rep.tried = tried;
        return Ok(rep);
    }
    let culprits = ddmin(cands, &mut |active| Ok(!t(active, &mut tried)?))?;
    if by == "flags" {
        let keep_on: Vec<String> = cands.iter().filter(|c| !culprits.contains(c)).cloned().collect();
        if t(&keep_on, &mut tried)? {
            rep.fastest_passing_flags_off = Some(culprits.clone());
        } else {
            rep.fastest_passing_flags_off = Some(cands.to_vec());
        }
    }
    rep.verdict = "found".into();
    rep.culprits = culprits;
    rep.tried = tried;
    Ok(rep)
}

fn class_name(c: FlagClass) -> &'static str {
    match c {
        FlagClass::Perf => "perf",
        FlagClass::Numerics => "numerics",
        FlagClass::Algorithm => "algorithm",
    }
}

fn pick(list: &str, all: Vec<String>) -> Res<Vec<String>> {
    if list.trim() == "all" {
        return Ok(all);
    }
    let want: Vec<String> = list.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    for w in &want {
        if !all.contains(w) {
            return Err(format!("unknown name `{w}` (known: {})", all.join(", ")));
        }
    }
    Ok(want)
}

pub fn verify_args(run: &PathBuf, layers: &[String], contract: &PathBuf, n: usize) -> VerifyArgs {
    VerifyArgs {
        out_dir: paths::VERIFY_OUT.into(),
        in_dir: paths::VERIFY_IN.into(),
        stage: false,
        truth: paths::TRUTH.into(),
        truth_lowp: paths::TRUTH_LOWP.into(),
        heldout: paths::HELDOUT.into(),
        rng: paths::RNG.into(),
        contract: contract.clone(),
        spec: paths::SPEC.into(),
        layers: layers.to_vec(),
        module: None,
        case: None,
        fast: false,
        replay: vec![],
        run: Some(run.clone()),
        flags_off: None,
        status: paths::STATUS.into(),
        out: format!(".tfa/bisect/trial{n}.json").into(),
    }
}

pub fn run(env: &Env, a: &BisectArgs) -> Res<Outcome> {
    let contract = Contract::load(&env.path(&a.contract))?;
    let (by, cands) = match &a.modules {
        Some(m) => {
            let all: Vec<String> = contract.modules.iter().filter(|(_, d)| !d.slots.is_empty()).map(|(k, _)| k.clone()).collect();
            let all = if all.is_empty() { contract.l1_cases.iter().map(|c| c.module.clone()).collect::<std::collections::BTreeSet<_>>().into_iter().collect() } else { all };
            ("modules", pick(m, all)?)
        }
        None => {
            let all: Vec<String> = contract.flags.iter().filter(|f| a.class.is_empty() || a.class.iter().any(|c| c == class_name(f.class))).map(|f| f.name.clone()).collect();
            ("flags", pick(a.flags.as_deref().unwrap_or("all"), all)?)
        }
    };
    let mut n = 0usize;
    let mut trial = |off: &[String], rep: &[String]| -> Res<bool> {
        n += 1;
        let mut va = verify_args(&a.run, &a.layers, &a.contract, n);
        va.flags_off = if off.is_empty() { None } else { Some(off.join(",")) };
        va.replay = rep.to_vec();
        let r = crate::verify::verify(env, &va, false)?;
        Ok(r.report.verdict == "pass")
    };
    let rep = search(by, &cands, &mut trial)?;
    rt::save(&env.path(&a.out), &rep)?;
    let mut t = vec![format!("bisect ({by}): {}  ({} trials)", rep.verdict, rep.tried.len())];
    match rep.verdict.as_str() {
        "found" => {
            t.push(format!("culprits: {}", rep.culprits.join(", ")));
            if let Some(f) = &rep.fastest_passing_flags_off {
                t.push(format!("fastest passing build: FTA_OFF={}", f.join(",")));
            }
            let hint = if by == "flags" {
                let owners: Vec<String> = rep.culprits.iter().filter_map(|c| contract.flags.iter().find(|f| &f.name == c)).map(|f| format!("{} ({})", f.name, f.module)).collect();
                format!("hint: the optimization(s) {} change results -> fix them or ship with them off", owners.join(", "))
            } else {
                format!("hint: with the other modules replayed, {} alone fails -> repair there (tfa verify --module {})", rep.culprits.join("+"), rep.culprits[0])
            };
            t.push(hint);
        }
        "clean" => t.push("everything passes with all candidates on / native".into()),
        _ => t.push(format!("still fails with every {} off/replayed -> the base code is wrong; see tfa verify", if by == "flags" { "flag" } else { "module" })),
    }
    t.push(format!("details: {}", a.out.display()));
    let verdict = if rep.verdict == "unresolved" { "fail" } else { "info" };
    Ok(Outcome::new(verdict, serde_json::to_value(&rep).unwrap_or(J::Null), t.join("\n")))
}
