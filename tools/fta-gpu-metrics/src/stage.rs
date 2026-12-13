use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StageEntry {
    pub file: String,
    pub function: String,
    pub pct: f64,
    pub samples: u64,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct FuncRange { pub name: String, pub first: u32, pub last: u32 }

fn strip_attrs(s: &str) -> String {
    let mut out = s.to_string();
    for kw in ["__launch_bounds__", "__attribute__", "__declspec", "alignas"] {
        while let Some(i) = out.find(kw) {
            let rest = &out[i + kw.len()..];
            let Some(open) = rest.find('(') else { out.replace_range(i..i + kw.len(), ""); continue };
            let mut depth = 0i32;
            let mut end = None;
            for (j, c) in rest[open..].char_indices() {
                if c == '(' { depth += 1; }
                if c == ')' { depth -= 1; if depth == 0 { end = Some(i + kw.len() + open + j + 1); break; } }
            }
            match end { Some(e) => out.replace_range(i..e, " "), None => { out.replace_range(i..i + kw.len(), ""); } }
        }
    }
    out
}

fn func_name(sig: &str) -> Option<String> {
    let sig = strip_attrs(sig);
    let p = sig.find('(')?;
    let head = sig[..p].trim_end();
    let name: String = head.chars().rev().take_while(|c| c.is_alphanumeric() || *c == '_' || *c == ':' || *c == '~').collect::<Vec<_>>().into_iter().rev().collect();
    let base = name.rsplit("::").next().unwrap_or("");
    if base.is_empty() || base.chars().next().is_some_and(|c| c.is_ascii_digit()) { return None; }
    if ["if", "for", "while", "switch", "catch", "return", "sizeof", "decltype", "static_assert"].contains(&base) { return None; }
    if !sig[p..].trim_end().ends_with(')') && !sig[p..].contains(')') { return None; }
    let tail = sig[sig.rfind(')')? + 1..].trim();
    if tail.contains('=') || tail.contains('(') { return None; }
    Some(name)
}

pub fn function_ranges(src: &str) -> Vec<FuncRange> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut cur: Option<(String, u32, i32)> = None;
    let mut sig = String::new();
    let mut sig_line = 0u32;
    let mut in_block = false;
    for (i, raw) in src.lines().enumerate() {
        let ln = i as u32 + 1;
        let mut line = String::new();
        let b = raw.as_bytes();
        let mut j = 0;
        let mut in_str: Option<u8> = None;
        while j < b.len() {
            if in_block { if b[j] == b'*' && b.get(j + 1) == Some(&b'/') { in_block = false; j += 2; } else { j += 1; } continue; }
            if let Some(q) = in_str { if b[j] == b'\\' { j += 2; continue; } if b[j] == q { in_str = None; } j += 1; continue; }
            if b[j] == b'/' && b.get(j + 1) == Some(&b'/') { break; }
            if b[j] == b'/' && b.get(j + 1) == Some(&b'*') { in_block = true; j += 2; continue; }
            if b[j] == b'"' || b[j] == b'\'' { in_str = Some(b[j]); j += 1; continue; }
            line.push(b[j] as char);
            j += 1;
        }
        if line.trim_start().starts_with('#') { continue; }
        for c in line.chars() {
            match c {
                '{' => {
                    if cur.is_none() {
                        if let Some(n) = func_name(&sig) { cur = Some((n, sig_line.max(1), depth)); }
                    }
                    depth += 1;
                    sig.clear();
                }
                '}' => {
                    depth -= 1;
                    if let Some((n, s, d)) = &cur { if depth == *d { out.push(FuncRange { name: n.clone(), first: *s, last: ln }); cur = None; } }
                    sig.clear();
                }
                ';' => sig.clear(),
                _ => {
                    if sig.trim().is_empty() && !c.is_whitespace() { sig_line = ln; }
                    sig.push(c);
                }
            }
        }
        sig.push(' ');
    }
    out
}

pub fn enclosing(ranges: &[FuncRange], line: u32) -> Option<&str> {
    ranges.iter().filter(|r| r.first <= line && line <= r.last).min_by_key(|r| r.last - r.first).map(|r| r.name.as_str())
}

pub fn split_source(src: &str) -> Option<(&str, u32)> {
    let (f, l) = src.rsplit_once(':')?;
    let l: u32 = l.parse().ok()?;
    (!f.is_empty() && l > 0).then_some((f, l))
}

pub fn rollup(samples: &[(String, u64)], total: u64, mut resolve: impl FnMut(&str, u32) -> Option<String>) -> Vec<StageEntry> {
    let mut acc: HashMap<(String, String), u64> = HashMap::new();
    for (src, n) in samples {
        let key = match split_source(src) {
            Some((f, l)) => (f.to_string(), resolve(f, l).unwrap_or_else(|| "?".into())),
            None => ("?".into(), "?".into()),
        };
        *acc.entry(key).or_insert(0) += n;
    }
    let total = total.max(1) as f64;
    let mut v: Vec<StageEntry> = acc.into_iter().map(|((file, function), samples)| StageEntry { file, function, pct: 100.0 * samples as f64 / total, samples }).collect();
    v.sort_by(|a, b| b.samples.cmp(&a.samples).then(a.file.cmp(&b.file)).then(a.function.cmp(&b.function)));
    v
}

#[derive(Default)]
pub struct SourceCache { files: HashMap<String, Option<Vec<FuncRange>>> }

impl SourceCache {
    pub fn function_at(&mut self, file: &str, line: u32) -> Option<String> {
        let r = self.files.entry(file.to_string()).or_insert_with(|| std::fs::read_to_string(file).ok().map(|s| function_ranges(&s)));
        r.as_ref().and_then(|r| enclosing(r, line)).map(|s| s.to_string())
    }
}
