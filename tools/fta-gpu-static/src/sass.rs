//! SASS instruction-mix analysis on `nvdisasm -c` text.
//! (SASS encodings are undocumented and change per arch, so decoding is delegated to
//! nvdisasm; everything else is parsed directly from the ELF.)

use std::collections::BTreeMap;

#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Mix {
    /// base opcode (e.g. "LDG", "FFMA", "HMMA") -> static count
    pub hist: BTreeMap<String, u64>,
    /// full LDG/STG/LDS/STS/LDL/STL variants (e.g. "LDG.E.128") -> count
    pub mem_variants: BTreeMap<String, u64>,
    pub total: u64,
    /// local-memory traffic per static site, bytes
    pub ldl_bytes: u64,
    pub stl_bytes: u64,
    pub uncached_global_loads: u64,
    pub vector_global_ops: u64,
}

/// Split nvdisasm output into per-function instruction lists.
pub fn split_functions(text: &str) -> BTreeMap<String, Vec<String>> {
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut cur: Option<String> = None;
    for line in text.lines() {
        let t = line.trim();
        if let Some(name) = t.strip_prefix(".text.").and_then(|r| r.strip_suffix(':')) {
            cur = Some(name.to_string());
            out.entry(name.to_string()).or_default();
            continue;
        }
        let Some(c) = &cur else { continue };
        // "/*0040*/   @!P0 LDG.E R2, desc[UR4][R2.64] ;"
        let Some(rest) = t.strip_prefix("/*") else { continue };
        let Some(close) = rest.find("*/") else { continue };
        let ins = rest[close + 2..].trim().trim_end_matches(';').trim();
        if ins.is_empty() || ins.starts_with('{') && ins.len() == 1 { continue; }
        let ins = ins.trim_start_matches('{').trim();
        out.get_mut(c).unwrap().push(ins.to_string());
    }
    out
}

fn opcode(ins: &str) -> &str {
    let mut it = ins.split_whitespace();
    let mut op = it.next().unwrap_or("");
    if op.starts_with('@') { op = it.next().unwrap_or(""); }
    op
}

fn width_bytes(op: &str) -> u64 {
    if op.contains(".128") { 16 } else if op.contains(".64") { 8 }
    else if op.contains(".U16") || op.contains(".S16") { 2 }
    else if op.contains(".U8") || op.contains(".S8") { 1 } else { 4 }
}

pub fn mix(instrs: &[String]) -> Mix {
    let mut m = Mix::default();
    for ins in instrs {
        let op = opcode(ins);
        if op.is_empty() { continue; }
        let base = op.split('.').next().unwrap_or(op).to_string();
        if base == "NOP" { continue; }
        m.total += 1;
        match base.as_str() {
            "LDG" | "STG" | "LDS" | "STS" | "LDL" | "STL" | "LD" | "ST" | "LDGSTS" | "ATOMG" | "RED" => {
                *m.mem_variants.entry(op.to_string()).or_default() += 1;
            }
            _ => {}
        }
        match base.as_str() {
            "LDL" => m.ldl_bytes += width_bytes(op),
            "STL" => m.stl_bytes += width_bytes(op),
            _ => {}
        }
        if base == "LDG" && (op.contains(".STRONG.SYS") || op.contains(".CV") || op.contains(".VOLATILE") || op.contains(".MMIO")) {
            m.uncached_global_loads += 1;
        }
        if (base == "LDG" || base == "STG") && (op.contains(".128") || op.contains(".64") || op.contains(".ENL2")) {
            m.vector_global_ops += 1;
        }
        *m.hist.entry(base).or_default() += 1;
    }
    m
}
