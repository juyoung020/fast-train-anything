use crate::aggregate::anyhow_lite::Result;
use crate::model::*;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex};

pub fn check_evidence(root: &Path, only: Option<String>, jobs: usize) -> Result<usize> {
    let recs: Vec<RepoRec> = load_records(root).into_iter().filter_map(|l| l.rec.ok()).collect();
    let cache_path = root.join("work").join("evidence_cache.json");
    let cache: BTreeMap<String, bool> = fs::read_to_string(&cache_path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    let mut todo: Vec<(String, String, String)> = vec![];
    for r in recs.iter().filter(|r| !r.is_doc() && only.as_ref().map_or(true, |o| &r.repo == o)) {
        let rf = r.commit.clone().unwrap_or_else(|| "HEAD".into());
        for t in &r.techniques {
            for e in &t.evidence {
                if let Some(p) = &e.path {
                    let p = p.trim().trim_start_matches('/').to_string();
                    if p.is_empty() || p.starts_with("http") {
                        continue;
                    }
                    let key = format!("{}@{}:{}", r.repo, rf, p);
                    if !cache.contains_key(&key) && !todo.iter().any(|x| x.0 == key) {
                        todo.push((key, format!("{}@{}", r.repo, rf), p));
                    }
                }
            }
        }
    }
    println!("evidence paths to check: {} (cached {})", todo.len(), cache.len());
    let cache = Arc::new(Mutex::new(cache));
    let queue = Arc::new(Mutex::new(todo));
    let mut hs = vec![];
    for _ in 0..jobs.max(1) {
        let (cache, queue) = (cache.clone(), queue.clone());
        hs.push(std::thread::spawn(move || loop {
            let item = queue.lock().unwrap().pop();
            let Some((key, rr, path)) = item else { break };
            let (repo, rf) = rr.split_once('@').unwrap();
            let url = format!("repos/{repo}/contents/{}?ref={rf}", encode_path(&path));
            let ok = Command::new("gh")
                .args(["api", &url, "--silent"])
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            cache.lock().unwrap().insert(key, ok);
        }));
    }
    for h in hs {
        let _ = h.join();
    }
    let cache = cache.lock().unwrap();
    fs::write(&cache_path, serde_json::to_string_pretty(&*cache)?)?;
    let bad: Vec<&String> = cache
        .iter()
        .filter(|(k, ok)| !**ok && only.as_ref().map_or(true, |o| k.starts_with(&format!("{o}@"))))
        .map(|(k, _)| k)
        .collect();
    for b in &bad {
        println!("  MISSING {b}");
    }
    println!("missing evidence paths: {}", bad.len());
    Ok(bad.len())
}

fn encode_path(p: &str) -> String {
    p.chars()
        .map(|c| match c {
            ' ' => "%20".to_string(),
            '#' => "%23".to_string(),
            '?' => "%3F".to_string(),
            c => c.to_string(),
        })
        .collect()
}

