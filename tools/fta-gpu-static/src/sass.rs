//! SASS instruction-mix analysis on `nvdisasm -c` text.
//! (SASS encodings are undocumented and change per arch, so instruction decoding is
//! delegated to nvdisasm; all resource metadata is parsed directly from the ELF.)

use std::collections::BTreeMap;

#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Mix {
    /// base opcode (e.g. "LDG", "FFMA", "HMMA") -> static count
    pub hist: BTreeMap<String, u64>,
    /// full memory-op variants (e.g. "LDG.E.128") -> count
    pub mem_variants: BTreeMap<String, u64>,
    pub total: u64,
    /// all local-memory traffic per static site, bytes (spills + local arrays)
    pub ldl_bytes: u64,
    pub stl_bytes: u64,
    /// subset of LDL/STL bytes at compiler-annotated spill/refill sites (EIATTR 0x55)
    pub spill_ld_bytes: u64,
    pub spill_st_bytes: u64,
    pub uncached_global_loads: u64,
    pub vector_global_ops: u64,
}

/// Split nvdisasm output into per-function (offset, instruction) lists.
pub fn split_functions(text: &str) -> BTreeMap<String, Vec<(u32, String)>> {
    let mut out: BTreeMap<String, Vec<(u32, String)>> = BTreeMap::new();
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
        let ins = rest[close + 2..].trim().trim_end_matches(';').trim().trim_start_matches('{').trim();
        if ins.is_empty() || ins == "}" { continue; }
        let off = u32::from_str_radix(rest[..close].trim(), 16).unwrap_or(u32::MAX);
        out.get_mut(c).unwrap().push((off, ins.to_string()));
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

/// `spill_sites`: sorted code offsets of spill/refill instructions, if known.
pub fn mix(instrs: &[(u32, String)], spill_sites: Option<&[u32]>) -> Mix {
    let mut m = Mix::default();
    let is_spill = |off: &u32| spill_sites.map_or(false, |s| s.binary_search(off).is_ok());
    for (off, ins) in instrs {
        let op = opcode(ins);
        if op.is_empty() { continue; }
        let base = op.split('.').next().unwrap_or(op).to_string();
        if base == "NOP" { continue; }
        m.total += 1;
        if matches!(base.as_str(), "LDG" | "STG" | "LDS" | "STS" | "LDL" | "STL" | "LD" | "ST" | "LDGSTS" | "ATOMG" | "RED" | "LDSM" | "STSM") {
            *m.mem_variants.entry(op.to_string()).or_default() += 1;
        }
        match base.as_str() {
            "LDL" => { m.ldl_bytes += width_bytes(op); if is_spill(off) { m.spill_ld_bytes += width_bytes(op); } }
            "STL" => { m.stl_bytes += width_bytes(op); if is_spill(off) { m.spill_st_bytes += width_bytes(op); } }
            _ => {}
        }
        if base == "LDG" && (op.contains(".STRONG.SYS") || op.contains(".CV") || op.contains(".VOLATILE") || op.contains(".MMIO")) {
            m.uncached_global_loads += 1;
        }
        if (base == "LDG" || base == "STG") && (op.contains(".128") || op.contains(".64")) {
            m.vector_global_ops += 1;
        }
        *m.hist.entry(base).or_default() += 1;
    }
    m
}
