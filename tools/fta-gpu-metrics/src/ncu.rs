//! Parser for `ncu --csv --page raw|details` output (accuracy cross-checks only).

use std::collections::BTreeMap;

/// Minimal RFC-4180 line splitter (quoted fields, doubled quotes).
pub fn split_csv(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut q = false;
    let mut it = line.chars().peekable();
    while let Some(ch) = it.next() {
        match (ch, q) {
            ('"', true) if it.peek() == Some(&'"') => { cur.push('"'); it.next(); }
            ('"', _) => q = !q,
            (',', false) => out.push(std::mem::take(&mut cur)),
            _ => cur.push(ch),
        }
    }
    out.push(cur);
    out
}

pub fn parse_num(s: &str) -> Option<f64> { s.replace(',', "").trim().parse().ok() }

/// Returns per-launch rows: (kernel name, metric -> value). Handles both
/// `--page details` (one row per metric) and `--page raw` (one row per launch, metric columns).
pub fn parse(csv: &str) -> Vec<(String, BTreeMap<String, f64>)> {
    let lines: Vec<&str> = csv.lines().filter(|l| l.starts_with('"')).collect();
    let Some(h) = lines.first() else { return Vec::new() };
    let hdr = split_csv(h);
    let col = |n: &str| hdr.iter().position(|x| x == n);
    let (Some(kn), id) = (col("Kernel Name"), col("ID")) else { return Vec::new() };
    let mut out: Vec<(String, BTreeMap<String, f64>)> = Vec::new();
    if let (Some(mn), Some(mv)) = (col("Metric Name"), col("Metric Value")) {
        let mut last_id = String::new();
        for l in &lines[1..] {
            let r = split_csv(l);
            let rid = id.and_then(|i| r.get(i).cloned()).unwrap_or_default();
            if out.is_empty() || rid != last_id { out.push((r[kn].clone(), BTreeMap::new())); last_id = rid; }
            if let Some(v) = r.get(mv).and_then(|v| parse_num(v)) { out.last_mut().unwrap().1.insert(r[mn].clone(), v); }
        }
    } else {
        for l in &lines[1..] {
            let r = split_csv(l);
            if r.get(kn).map(|s| s.is_empty()).unwrap_or(true) { continue; } // units row
            let mut m = BTreeMap::new();
            for (i, h) in hdr.iter().enumerate() { if h.contains("__") { if let Some(v) = r.get(i).and_then(|v| parse_num(v)) { m.insert(h.clone(), v); } } }
            out.push((r[kn].clone(), m));
        }
    }
    out
}
