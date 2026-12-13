use crate::util::*;
use serde::Deserialize;
use serde_json::{json, Value as J};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;

pub const YAML: &str = include_str!("../tool_registry.yaml");
pub const USAGE: &str = ".tfa/tool_usage.jsonl";
pub const TIERS: &[&str] = &["core", "flow", "cli_only"];

#[derive(Deserialize, Debug, Clone)]
pub struct Entry {
    pub tool: String,
    pub cli: String,
    pub tier: String,
    #[serde(default)]
    pub roles: Vec<String>,
    pub when_to_use: String,
    pub upstream_trigger: String,
    #[serde(default)]
    pub desc: String,
}

#[derive(Deserialize, Debug, Clone)]
pub struct Registry {
    pub roles: Vec<String>,
    #[serde(default)]
    pub models: BTreeMap<String, String>,
    pub max_core_per_role: usize,
    pub tools: Vec<Entry>,
}

impl Registry {
    pub fn parse(text: &str) -> Res<Registry> {
        serde_yaml::from_str(text).map_err(|e| format!("tool_registry.yaml: {e}"))
    }
    pub fn get(&self, tool: &str) -> Option<&Entry> {
        self.tools.iter().find(|e| e.tool == tool)
    }
    pub fn core(&self, role: &str) -> Vec<&Entry> {
        self.tools.iter().filter(|e| e.tier == "core" && e.roles.iter().any(|r| r == role)).collect()
    }
    pub fn for_argv(&self, words: &[&str]) -> Option<&Entry> {
        self.tools
            .iter()
            .filter(|e| e.cli.starts_with("tfa "))
            .filter(|e| {
                let c: Vec<&str> = e.cli.split_whitespace().skip(1).collect();
                c.len() <= words.len() && c.iter().zip(words).all(|(a, b)| a == b)
            })
            .max_by_key(|e| e.cli.split_whitespace().count())
    }
    pub fn problems(&self, mcp_tools: &[&str]) -> Vec<String> {
        let mut out = vec![];
        let mut seen = std::collections::BTreeSet::new();
        for e in &self.tools {
            if !seen.insert(e.tool.as_str()) {
                out.push(format!("{}: listed twice", e.tool));
            }
            if !TIERS.contains(&e.tier.as_str()) {
                out.push(format!("{}: tier {} is not core | flow | cli_only", e.tool, e.tier));
            }
            if e.roles.iter().any(|r| !self.roles.contains(r)) {
                out.push(format!("{}: roles {:?} not in {:?}", e.tool, e.roles, self.roles));
            }
            if (e.tier == "core") == e.roles.is_empty() {
                out.push(format!("{}: a core tool needs roles, a {} tool has none", e.tool, e.tier));
            }
            if !e.when_to_use.starts_with("Use when") {
                out.push(format!("{}: when_to_use must start with \"Use when\"", e.tool));
            }
            if e.when_to_use.contains('\n') {
                out.push(format!("{}: when_to_use must be one line", e.tool));
            }
            if e.upstream_trigger.trim().is_empty() {
                out.push(format!("{}: upstream_trigger is empty", e.tool));
            }
            if e.tool.starts_with("tfa_") && e.tier == "core" && !mcp_tools.contains(&e.tool.as_str()) {
                out.push(format!("{}: {} but no MCP tool implements it", e.tool, e.tier));
            }
        }
        for t in mcp_tools {
            match self.get(t) {
                None => out.push(format!("{t}: MCP tool missing from tool_registry.yaml")),
                Some(e) if e.tier != "core" => out.push(format!("{t}: MCP tool marked {}", e.tier)),
                _ => {}
            }
        }
        for r in &self.roles {
            let n = self.core(r).len();
            if n > self.max_core_per_role {
                out.push(format!("role {r}: {n} core tools (max {})", self.max_core_per_role));
            }
        }
        out
    }
}

pub fn get() -> &'static Registry {
    static R: OnceLock<Registry> = OnceLock::new();
    R.get_or_init(|| Registry::parse(YAML).expect("tool_registry.yaml"))
}

pub fn last_cand_id(project: &Path) -> Option<String> {
    let t = std::fs::read_to_string(project.join(crate::judge::CANDIDATES)).ok()?;
    let l = t.lines().rev().find(|l| !l.trim().is_empty())?;
    serde_json::from_str::<J>(l).ok()?.get("id").map(|v| v.as_str().map(String::from).unwrap_or_else(|| v.to_string()))
}

pub struct Usage<'a> {
    pub role: &'a str,
    pub tool: &'a str,
    pub ms: u128,
    pub out_bytes: usize,
    pub trigger: Option<&'a str>,
    pub cand_id: Option<String>,
}

pub fn log_usage(project: &Path, u: &Usage) {
    if !project.join(".tfa").is_dir() {
        return;
    }
    let tier = get().get(u.tool).map(|e| e.tier.as_str()).unwrap_or("unlisted");
    let cand = u.cand_id.clone().or_else(|| last_cand_id(project));
    let row = json!({"ts": now(), "role": u.role, "tool": u.tool, "tier": tier, "ms": u.ms, "out_bytes": u.out_bytes,
        "trigger": u.trigger, "cand_id": cand, "unique_kill": J::Null, "decision_changed": J::Null});
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(project.join(USAGE)) {
        let _ = writeln!(f, "{row}");
    }
}

pub fn rollup(rows: &[J]) -> J {
    let mut per: BTreeMap<String, J> = BTreeMap::new();
    for r in rows {
        let t = r["tool"].as_str().unwrap_or("?").to_string();
        let e = per.entry(t.clone()).or_insert_with(|| {
            json!({"tool": t, "tier": r["tier"], "calls": 0, "ms": 0, "out_bytes": 0, "decision_changed": 0, "unique_kill": 0, "roles": [], "triggers": {}})
        });
        e["calls"] = json!(e["calls"].as_u64().unwrap_or(0) + 1);
        e["ms"] = json!(e["ms"].as_u64().unwrap_or(0) + r["ms"].as_u64().unwrap_or(0));
        e["out_bytes"] = json!(e["out_bytes"].as_u64().unwrap_or(0) + r["out_bytes"].as_u64().unwrap_or(0));
        if r["decision_changed"] == json!(true) {
            e["decision_changed"] = json!(e["decision_changed"].as_u64().unwrap_or(0) + 1);
        }
        if r["unique_kill"] == json!(true) {
            e["unique_kill"] = json!(e["unique_kill"].as_u64().unwrap_or(0) + 1);
        }
        if let Some(role) = r["role"].as_str() {
            let roles = e["roles"].as_array_mut().unwrap();
            if !roles.iter().any(|x| x == role) {
                roles.push(json!(role));
            }
        }
        if let Some(tr) = r["trigger"].as_str() {
            let n = e["triggers"][tr].as_u64().unwrap_or(0) + 1;
            e["triggers"][tr] = json!(n);
        }
    }
    let mut tools: Vec<J> = per.into_values().collect();
    tools.sort_by(|a, b| b["calls"].as_u64().cmp(&a["calls"].as_u64()));
    let unused: Vec<&str> = get().tools.iter().filter(|e| e.tier == "core" && !tools.iter().any(|t| t["tool"] == e.tool.as_str())).map(|e| e.tool.as_str()).collect();
    json!({"calls": rows.len(), "tools": tools, "unused": unused})
}
