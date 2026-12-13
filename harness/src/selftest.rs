use crate::contract_check::{check, Problem};
use crate::contract_types::Contract;
use crate::judge::{decide, Decision, Input, Kernel};
use crate::placement_types::Vocab;
use crate::registry::Registry;
use crate::spec_types::Spec;
use crate::util::*;
use serde_json::{json, Value as J};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

const CONTRACT: &str = include_str!("../tests/fixtures/cartpole_ppo/contract.yaml");
const SPEC: &str = include_str!("../tests/fixtures/cartpole_ppo/spec.yaml");
const VOCAB: &str = include_str!("../../ontology/cards/vocab.yaml");

fn rules_of(ps: &[Problem]) -> BTreeSet<String> {
    ps.iter().map(|p| p.rule.clone()).collect()
}

fn contract_plants() -> Res<Vec<(&'static str, bool, String)>> {
    let vocab: Vocab = serde_yaml::from_str(VOCAB).map_err(|e| format!("vocab: {e}"))?;
    let spec: Spec = serde_yaml::from_str(SPEC).map_err(|e| format!("spec: {e}"))?;
    let techs = BTreeSet::new();
    let clean = Contract::parse(CONTRACT)?;
    let base = rules_of(&check(&clean, Some(&spec), &vocab, &techs));
    let caught = |c: &Contract, rule: &str| -> (bool, String) {
        let got = rules_of(&check(c, Some(&spec), &vocab, &techs));
        (got.contains(rule) && !base.contains(rule), format!("rules {got:?}"))
    };
    let mut out = vec![];
    let mut c = clean.clone();
    if let Some(k) = c.kernels.iter_mut().find(|k| k.name == "sim_step") {
        k.writes.push("act_buf".into());
    }
    let (ok, d) = caught(&c, "owner");
    out.push(("contract_two_owners", ok, d));
    let mut c = clean.clone();
    c.events.clear();
    let (ok, d) = caught(&c, "event");
    out.push(("contract_missing_event", ok, d));
    Ok(out)
}

fn lint_plants(base: &Path) -> Res<Vec<(&'static str, bool, String)>> {
    let plants: &[(&str, &str, &str)] = &[
        ("lint_spawns_python", "src/main.rs", "fn main() { std::process::Command::new(\"python\").arg(\"ref.py\").status().unwrap(); }\n"),
        ("lint_framework_dependency", "Cargo.toml", "[package]\nname = \"n\"\n[dependencies]\ntch = \"0.15\"\n"),
        ("lint_reads_truth", "src/lib.rs", "pub fn t() -> String { std::fs::read_to_string(\".tfa/baseline/truth/x.bin\").unwrap() }\n"),
    ];
    let mut out = vec![];
    let clean = base.join("lint_clean");
    fs::create_dir_all(clean.join("src")).map_err(|e| e.to_string())?;
    fs::write(clean.join("src/main.rs"), "fn main() { println!(\"{}\", 1 + 1); }\n").map_err(|e| e.to_string())?;
    let c = crate::native_lint::lint(&clean, &[], None);
    out.push(("lint_clean_passes", c.hits.is_empty(), format!("{} hits", c.hits.len())));
    for (name, file, text) in plants {
        let d = base.join(name);
        let p = d.join(file);
        fs::create_dir_all(p.parent().unwrap()).map_err(|e| e.to_string())?;
        fs::write(&p, text).map_err(|e| e.to_string())?;
        let l = crate::native_lint::lint(&d, &[], None);
        out.push((*name, !l.hits.is_empty(), format!("{} hits", l.hits.len())));
    }
    Ok(out)
}

fn judge_plants() -> Vec<(&'static str, bool, String)> {
    let k = |n: &str, m: f64, b: f64| Kernel { name: n.into(), module: "sim".into(), class: "serial-latency".into(), measured_us: m, bound_us: b, ..Default::default() };
    let i = Input { step_us: 140.0, ideal_us: 10.0, design_us: 15.0, l1_bytes: crate::judge::DEFAULT_L1_BYTES, kernels: vec![k("a", 120.0, 10.0), k("b", 20.0, 19.0)], ..Default::default() };
    let d = decide(&i);
    let next = d.next();
    let ok = matches!(d, Decision::Diagnose { .. }) && next.iter().any(|n| n.starts_with("fta-prof run --mode deep")) && next.iter().any(|n| n.starts_with("fta-prof check"));
    vec![("judge_diagnose_points_to_fta_prof", ok, format!("{} -> {next:?}", d.name()))]
}

fn registry_plants() -> Vec<(&'static str, bool, String)> {
    let live: Vec<&str> = crate::mcp::TOOLS.iter().map(|t| t.name).chain(["tfa_result"]).collect();
    let reg = crate::registry::get();
    let p = reg.problems(&live);
    let mut out = vec![("registry_consistent", p.is_empty(), format!("{p:?}"))];
    let mut missing = live.clone();
    missing.push("tfa_unlisted_tool");
    out.push(("registry_unlisted_mcp_tool", reg.problems(&missing).iter().any(|x| x.contains("tfa_unlisted_tool")), "MCP tool without registry entry".into()));
    let mut crowded: Registry = reg.clone();
    for e in crowded.tools.iter_mut() {
        if e.tier == "flow" {
            e.tier = "core".into();
            e.roles = vec!["planner".into()];
        }
    }
    out.push(("registry_core_overflow", crowded.problems(&live).iter().any(|x| x.contains("core tools (max")), "every flow tool promoted to a planner core tool".into()));
    let mut vague = reg.clone();
    vague.tools[0].when_to_use = "Runs the flow.".into();
    out.push(("registry_when_to_use_vague", vague.problems(&live).iter().any(|x| x.contains("Use when")), "when_to_use without a trigger".into()));
    out
}

pub fn run(keep: bool) -> Res<Outcome> {
    let base = std::env::temp_dir().join(format!("tfa-selftest-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let mut rows = contract_plants()?;
    rows.extend(lint_plants(&base)?);
    rows.extend(judge_plants());
    rows.extend(registry_plants());
    if !keep {
        let _ = fs::remove_dir_all(&base);
    }
    let all_ok = rows.iter().all(|r| r.1);
    let results: Vec<J> = rows.iter().map(|(n, ok, d)| json!({"plant": n, "caught_as_expected": ok, "detail": d})).collect();
    let mut text = format!("{} selftest: {}/{} plants behaved as expected\n", if all_ok { "PASS" } else { "FAIL" }, rows.iter().filter(|r| r.1).count(), rows.len());
    for (n, ok, d) in &rows {
        text.push_str(&format!("  {} {:<36} {}\n", if *ok { "ok  " } else { "MISS" }, n, clip(d, 160)));
    }
    Ok(Outcome::new(if all_ok { "pass" } else { "fail" }, json!({"plants": results}), text))
}
