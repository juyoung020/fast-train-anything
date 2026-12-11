//! `tfa card audit` — Task E3. Interface: skills/training-fast-anything/interfaces.md.
//!
//! End measurement (fta-prof `summary.json`) -> repair items per owning module (`.tfa/audit.json`).
//! - each finding with severity >= `--min-severity` becomes one item
//! - kernel = the contract kernel named in the finding's `where`/`evidence` (longest name wins);
//!   module/slot from the contract (or the `sol_table` row). A finding naming no kernel (gpu-idle,
//!   host-sync-in-loop, ...) is about the step loop and goes to `runner`.
//! - menu = (fta-prof mapping for the rule ∪ ids any card placed `repair:<rule>`) — a union, so neither
//!   side's knowledge is lost — then restricted to what can apply to this kernel: drop ids that no card
//!   applies in v1 (only `v2`/`none`), and ids that are only slot-menu techniques of *other* slot kinds.
//!   Ids placed `slot:<this kind>` that fta-prof maps to the rule come first.
use crate::audit_types::{Audit, AuditItem, AuditVerdict, SolCell};
use crate::card_coverage::{fta_prof_mapping, load_all};
use crate::native_cli::{paths, CardAuditArgs, Env};
use crate::placement_types::{Place, Placement};
use crate::unit::Outcome;
use crate::util::Res;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

#[derive(Debug, Clone)]
struct Kernel {
    name: String,
    module: String,
    slot: Option<String>,
}

fn contract_kernels(p: &Path) -> Vec<Kernel> {
    let Ok(t) = std::fs::read_to_string(p) else { return vec![] };
    let Ok(v) = serde_yaml::from_str::<serde_yaml::Value>(&t) else { return vec![] };
    v["kernels"]
        .as_sequence()
        .map(|s| {
            s.iter()
                .filter_map(|k| Some(Kernel { name: k["name"].as_str()?.into(), module: k["module"].as_str().unwrap_or("runner").into(), slot: k["slot"].as_str().map(String::from) }))
                .collect()
        })
        .unwrap_or_default()
}

/// The repair menu for `rule` on a kernel of slot kind `slot`.
pub fn menu(rule: &str, slot: Option<&str>, mapping: &BTreeMap<String, Vec<String>>, placements: &BTreeMap<String, Vec<Placement>>) -> Vec<String> {
    let mut by_id: BTreeMap<&str, Vec<&Place>> = BTreeMap::new();
    for p in placements.values().flatten() {
        by_id.entry(&p.id).or_default().push(&p.place);
    }
    let mapped: Vec<&str> = mapping.get(rule).map(|v| v.iter().map(String::as_str).collect()).unwrap_or_default();
    let repair: Vec<&str> = by_id.iter().filter(|(_, ps)| ps.iter().any(|p| matches!(p, Place::Repair(r) if r == rule))).map(|(i, _)| *i).collect();
    let keep = |id: &str| -> bool {
        let Some(ps) = by_id.get(id) else { return true }; // unplaced mapping id: fta-prof's word stands
        let active: Vec<&&Place> = ps.iter().filter(|p| !matches!(p, Place::V2 | Place::None)).collect();
        if active.is_empty() {
            return false;
        }
        let other_slot_only = active.iter().all(|p| matches!(p, Place::Slot(k) if Some(k.as_str()) != slot));
        !other_slot_only
    };
    let this_slot = |id: &str| by_id.get(id).is_some_and(|ps| ps.iter().any(|p| matches!(p, Place::Slot(k) if Some(k.as_str()) == slot)));
    let mut seen = BTreeSet::new();
    let mut first = vec![];
    let mut rest = vec![];
    for id in mapped.into_iter().chain(repair) {
        if seen.insert(id) && keep(id) {
            if this_slot(id) { first.push(id.to_string()) } else { rest.push(id.to_string()) }
        }
    }
    first.extend(rest);
    first
}

fn clip(s: &str, n: usize) -> String {
    if s.chars().count() <= n { s.into() } else { s.chars().take(n).collect::<String>() + "…" }
}

/// Pure core: summary.json value + contract kernels + placements -> Audit.
fn build(summary: &Value, kernels: &[Kernel], placements: &BTreeMap<String, Vec<Placement>>, min_severity: f64) -> Audit {
    let sol_table: Vec<Value> = summary["sol_table"].as_array().cloned().unwrap_or_default();
    let mut ks: Vec<Kernel> = kernels.to_vec();
    for r in &sol_table {
        if let Some(n) = r["kernel"].as_str() {
            if !ks.iter().any(|k| k.name == n) {
                ks.push(Kernel { name: n.into(), module: r["module"].as_str().unwrap_or("runner").into(), slot: r["slot"].as_str().map(String::from) });
            }
        }
    }
    ks.sort_by_key(|k| std::cmp::Reverse(k.name.len()));
    let mapping = fta_prof_mapping();
    let mut items: BTreeMap<String, Vec<AuditItem>> = BTreeMap::new();
    for f in summary["findings"].as_array().into_iter().flatten() {
        let sev = f["severity"].as_f64().unwrap_or(0.0);
        if sev < min_severity {
            continue;
        }
        let rule = f["id"].as_str().unwrap_or("").to_string();
        let hay = format!("{} {}", f["where"].as_str().unwrap_or(""), f["evidence"].as_str().unwrap_or(""));
        let k = ks.iter().find(|k| hay.contains(&k.name));
        let sol = k.and_then(|k| sol_table.iter().find(|r| r["kernel"] == k.name.as_str())).and_then(|r| {
            Some(SolCell { bw_pct: r["bw_pct"].as_f64()?, flops_pct: r["flops_pct"].as_f64()?, bound: r["bound"].as_str().unwrap_or("").into() })
        });
        let slot = k.and_then(|k| k.slot.clone());
        let module = k.map(|k| k.module.clone()).unwrap_or_else(|| "runner".into());
        let mut techniques = menu(&rule, slot.as_deref(), &mapping, placements);
        // fta-prof's own list for this finding (already from the same mapping) adds nothing new but keep any extra it carries
        for t in f["techniques"].as_array().into_iter().flatten().filter_map(Value::as_str) {
            if !techniques.iter().any(|x| x == t) && menu_keeps(t, slot.as_deref(), placements) {
                techniques.push(t.into());
            }
        }
        let evidence = clip(&[f["where"].as_str().unwrap_or(""), f["evidence"].as_str().unwrap_or("")].iter().filter(|s| !s.is_empty()).cloned().collect::<Vec<_>>().join(": "), 400);
        let level = crate::audit_types::finding_level(&rule, k.map(|k| k.name.as_str())).to_string();
        items.entry(module.clone()).or_default().push(AuditItem { module, kernel: k.map(|k| k.name.clone()), slot, finding: rule, severity: sev, techniques, sol, evidence, level });
    }
    for v in items.values_mut() {
        v.sort_by(|a, b| b.severity.partial_cmp(&a.severity).unwrap_or(std::cmp::Ordering::Equal));
    }
    Audit { verdict: if items.is_empty() { AuditVerdict::Clean } else { AuditVerdict::Repair }, items, sol_table }
}

fn menu_keeps(id: &str, slot: Option<&str>, placements: &BTreeMap<String, Vec<Placement>>) -> bool {
    let one: BTreeMap<String, Vec<String>> = [("_".to_string(), vec![id.to_string()])].into();
    !menu("_", slot, &one, placements).is_empty()
}

/// Audit from explicit inputs (tests and the flow).
pub fn audit(prof: &Path, contract: &Path, placement_dir: &Path, min_severity: f64) -> Res<Audit> {
    let sp = prof.join("summary.json");
    let s = std::fs::read_to_string(&sp).map_err(|e| format!("{}: {e} (run the end measurement first)", sp.display()))?;
    let summary: Value = serde_json::from_str(&s).map_err(|e| format!("{}: {e}", sp.display()))?;
    Ok(build(&summary, &contract_kernels(contract), &load_all(placement_dir)?, min_severity))
}

pub fn run(env: &Env, a: &CardAuditArgs) -> Res<Outcome> {
    let pd = match &a.placement_dir {
        Some(p) => env.path(p),
        None => env.plugin_root()?.join(paths::PLACEMENT),
    };
    let au = audit(&env.path(&a.prof), &env.path(&a.contract), &pd, a.min_severity)?;
    au.save(&env.path(&a.out))?;
    let n: usize = au.items.values().map(Vec::len).sum();
    let mut t = match au.verdict {
        AuditVerdict::Clean => format!("audit: clean (no finding >= {:.0}% of step time)\n", a.min_severity * 100.0),
        AuditVerdict::Repair => format!("audit: {n} repair items in {} modules ({} structural -> planner) -> {}\n", au.items.len(), au.structural().len(), a.out.display()),
    };
    let mut all: Vec<&AuditItem> = au.items.values().flatten().collect();
    all.sort_by(|a, b| b.severity.partial_cmp(&a.severity).unwrap_or(std::cmp::Ordering::Equal));
    for i in all.iter().take(9) {
        let sol = i.sol.as_ref().map(|s| format!(" bw {:.0}% flops {:.0}% {}", s.bw_pct, s.flops_pct, s.bound)).unwrap_or_default();
        t += &format!(
            "{:<8} {:<10} {:<26} {:4.1}%  {}{}{}  menu: {}\n",
            i.module,
            i.level,
            i.finding,
            i.severity * 100.0,
            i.kernel.as_deref().unwrap_or("-"),
            i.slot.as_deref().map(|s| format!(" [{s}]")).unwrap_or_default(),
            sol,
            i.techniques.iter().take(3).cloned().collect::<Vec<_>>().join(", ")
        );
    }
    let v = if au.verdict == AuditVerdict::Clean { "pass" } else { "info" };
    Ok(Outcome::new(v, json!(au), t))
}

