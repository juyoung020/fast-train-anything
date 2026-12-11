//! Parser for `ptxas -v` / `nvcc -Xptxas -v` build logs.

use std::collections::BTreeMap;

#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PtxasEntry {
    pub name: String,
    pub arch: String,
    pub regs: u32,
    pub barriers: u32,
    pub stack_frame_b: u32,
    pub spill_store_b: u32,
    pub spill_load_b: u32,
    pub smem_b: u32,
    pub cmem: BTreeMap<u32, u32>,
}

fn num_before(s: &str, suffix: &str) -> Option<u32> {
    let i = s.find(suffix)?;
    s[..i].trim_end().rsplit(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
}

fn quoted(s: &str) -> Option<&str> {
    let a = s.find('\'')? + 1;
    let b = a + s[a..].find('\'')?;
    Some(&s[a..b])
}

/// Returns one entry per (kernel, arch). Device (non-entry) functions are included too.
pub fn parse(log: &str) -> Vec<PtxasEntry> {
    let mut out: Vec<PtxasEntry> = Vec::new();
    let mut cur: Option<usize> = None;
    let mut arch = String::new();
    for line in log.lines() {
        let l = line.trim();
        if l.contains("Compiling entry function") || l.contains("Function properties for") {
            let name = if l.contains("Compiling entry function") {
                let n = quoted(l).unwrap_or("").to_string();
                if let Some(a) = l.rsplit("for '").next() { arch = a.trim_end_matches('\'').to_string(); }
                n
            } else {
                l.rsplit("Function properties for").next().unwrap_or("").trim().to_string()
            };
            if let Some(i) = out.iter().position(|e| e.name == name && e.arch == arch) { cur = Some(i); }
            else { out.push(PtxasEntry { name, arch: arch.clone(), ..Default::default() }); cur = Some(out.len() - 1); }
            continue;
        }
        let Some(i) = cur else { continue };
        let e = &mut out[i];
        if l.contains("bytes stack frame") {
            e.stack_frame_b = num_before(l, "bytes stack frame").unwrap_or(0);
            e.spill_store_b = num_before(l, "bytes spill stores").unwrap_or(0);
            e.spill_load_b = num_before(l, "bytes spill loads").unwrap_or(0);
        } else if l.contains("Used") && l.contains("registers") {
            e.regs = num_before(l, "registers").unwrap_or(0);
            e.barriers = num_before(l, "barriers").unwrap_or(0);
            e.smem_b = num_before(l, "bytes smem").unwrap_or(0);
            for part in l.split(',') {
                let p = part.trim();
                if let (Some(b), Some(open)) = (p.find("bytes cmem["), p.find('[')) {
                    let bank = p[open + 1..].trim_end_matches(']').parse().unwrap_or(0);
                    let v = p[..b].trim().parse().unwrap_or(0);
                    e.cmem.insert(bank, v);
                }
            }
        }
    }
    out
}
