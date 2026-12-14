use crate::util::Outcome;
use serde_json::{json, Value as J};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

pub const INDEX_REL: &str = "ontology/search/embeddings.bin";
const MAGIC: &[u8; 8] = b"TFAEMB01";
const DEPTH: usize = 200;

#[derive(Clone, Debug)]
pub struct Chunk {
    pub id: String,
    pub kind: &'static str,
        pub tech: String,
    pub summary: String,
    pub snippet: String,
    pub source: String,
        pub title: String,
    pub text: String,
            pub active: bool,
}
impl Chunk {
    pub fn doc(&self) -> String {
        fta_embed::doc_prompt(&self.title, &self.text)
    }
    pub fn hash(&self) -> u64 {
        fnv(self.doc().as_bytes())
    }
}

fn fnv(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn clip(s: &str, n: usize) -> String {
    let s = s.trim();
    if s.chars().count() <= n {
        return s.to_string();
    }
    let mut o: String = s.chars().take(n).collect();
    o.push('…');
    o
}
fn one_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}
fn strip_links(s: &str) -> String {
    let re = regex::Regex::new(r"\]\([^)]*\)").unwrap();
    re.replace_all(s, "]").to_string()
}
fn ystr(v: &serde_yaml::Value) -> String {
    match v {
        serde_yaml::Value::String(s) => s.clone(),
        serde_yaml::Value::Null => String::new(),
        serde_yaml::Value::Sequence(a) => a.iter().map(ystr).filter(|s| !s.is_empty()).collect::<Vec<_>>().join("; "),
        serde_yaml::Value::Mapping(m) => m.iter().map(|(k, v)| format!("{}: {}", ystr(k), ystr(v))).collect::<Vec<_>>().join(", "),
        other => serde_yaml::to_string(other).unwrap_or_default().trim().to_string(),
    }
}

pub fn chunks(root: &Path) -> Result<Vec<Chunk>, String> {
    let mut sig = format!("v1|{}", std::fs::canonicalize(root).unwrap_or(root.to_path_buf()).display());
    for d in ["ontology/techniques", "ontology/repos", "ontology/cards/placement", "analyses"] {
        let (mut n, mut bytes, mut mt) = (0u64, 0u64, 0u128);
        for e in std::fs::read_dir(root.join(d)).into_iter().flatten().flatten() {
            if let Ok(m) = e.metadata() {
                n += 1;
                bytes += m.len();
                mt = mt.max(m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_nanos()).unwrap_or(0));
            }
        }
        sig += &format!("|{d}:{n}:{bytes}:{mt}");
    }
    let file = std::env::temp_dir().join(format!("tfa-onto-chunks-{:016x}.json", fnv(sig.as_bytes())));
    let kind = |k: &str| -> Option<&'static str> { ["technique", "evidence", "card", "note"].into_iter().find(|x| *x == k) };
    if let Some(v) = std::fs::read(&file).ok().and_then(|b| serde_json::from_slice::<Vec<J>>(&b).ok()) {
        let st = |x: &J| x.as_str().unwrap_or("").to_string();
        let cs: Option<Vec<Chunk>> = v.iter().map(|c| Some(Chunk { id: st(&c[0]), kind: kind(c[1].as_str()?)?, tech: st(&c[2]), summary: st(&c[3]), snippet: st(&c[4]), source: st(&c[5]), title: st(&c[6]), text: st(&c[7]), active: c[8].as_bool()? })).collect();
        if let Some(cs) = cs.filter(|c| !c.is_empty()) {
            return Ok(cs);
        }
    }
    let cs = build_chunks(root)?;
    let v: Vec<J> = cs.iter().map(|c| json!([c.id, c.kind, c.tech, c.summary, c.snippet, c.source, c.title, c.text, c.active])).collect();
    let tmp = file.with_extension(format!("tmp{}", std::process::id()));
    if std::fs::write(&tmp, serde_json::to_vec(&v).unwrap_or_default()).is_ok() {
        let _ = std::fs::rename(&tmp, &file);
    }
    Ok(cs)
}

pub fn build_chunks(root: &Path) -> Result<Vec<Chunk>, String> {
    let mut out = Vec::new();
    let mut files: Vec<PathBuf> = std::fs::read_dir(root.join("ontology/techniques")).map_err(|e| format!("ontology/techniques: {e}"))?.flatten().map(|e| e.path()).filter(|p| p.extension().map(|x| x == "md").unwrap_or(false)).collect();
    files.sort();
    for f in files {
        let id = f.file_stem().unwrap().to_string_lossy().to_string();
        let md = std::fs::read_to_string(&f).map_err(|e| e.to_string())?;
        let first = md.lines().next().unwrap_or("").trim_start_matches('#').trim();
        let title = first.split(" (`").next().unwrap_or(first).trim().to_string();
        let mut body = Vec::new();
        let mut snippet = String::new();
        let mut in_code = false;
        for l in md.lines().skip(1) {
            if l.starts_with("```") {
                in_code = !in_code;
                continue;
            }
            let l = strip_links(l);
            let t = l.trim();
            if t.is_empty() || t.starts_with("- Evidence:") {
                continue;
            }
            if snippet.is_empty() && t.starts_with("- Use in training:") {
                snippet = t.trim_start_matches("- Use in training:").trim().to_string();
            }
            body.push(t.to_string());
        }
        if snippet.is_empty() {
            snippet = body.iter().find(|l| l.starts_with("- Effect:")).cloned().unwrap_or_default();
        }
        let text = clip(&format!("{id}\n{}", body.join("\n")), 1600);
        let etitle = format!("{title} ({})", id.replace('-', " "));
        out.push(Chunk { id: id.clone(), kind: "technique", tech: id.clone(), summary: title, snippet: clip(&one_line(&snippet), 220), source: format!("ontology/techniques/{id}.md"), title: etitle, text, active: true });
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(root.join("ontology/repos")).map_err(|e| format!("ontology/repos: {e}"))?.flatten().map(|e| e.path()).filter(|p| p.extension().map(|x| x == "yaml").unwrap_or(false)).collect();
    files.sort();
    for f in files {
        let y: serde_yaml::Value = match serde_yaml::from_str(&std::fs::read_to_string(&f).map_err(|e| e.to_string())?) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let repo = ystr(&y["repo"]);
        let commit = ystr(&y["commit"]);
        let c7: String = commit.chars().take(7).collect();
        let url = ystr(&y["url"]);
        let rel = format!("ontology/repos/{}", f.file_name().unwrap().to_string_lossy());
        let summary = ystr(&y["summary"]);
        let names: Vec<String> = y["techniques"].as_sequence().map(|s| s.iter().map(|t| ystr(&t["id"])).collect()).unwrap_or_default();
        out.push(Chunk {
            id: format!("repo:{repo}"),
            kind: "evidence",
            tech: String::new(),
            summary: clip(&one_line(&summary), 160),
            snippet: clip(&format!("techniques: {}", names.join(", ")), 220),
            source: format!("{rel} ({repo}@{c7})"),
            title: repo.clone(),
            active: true,
            text: clip(&format!("repository {repo}@{c7}: {summary}\ndomains: {}\ntechniques: {}", ystr(&y["domains"]), names.join(", ")), 1600),
        });
        for t in y["techniques"].as_sequence().into_iter().flatten() {
            let tid = ystr(&t["id"]);
            let name = ystr(&t["name"]);
            let ev: Vec<(String, String)> = t["evidence"].as_sequence().map(|s| s.iter().map(|e| (ystr(&e["path"]), ystr(&e["symbol"]))).collect()).unwrap_or_default();
            let path = ev.first().map(|e| e.0.clone()).unwrap_or_default();
            let ctx = format!("evidence for technique {tid} ({name}) from {repo}@{c7}, {path}");
            let excerpt = ystr(&t["excerpt"]);
            let syms: Vec<String> = ev.iter().map(|(p, s)| if s.is_empty() { p.clone() } else { format!("{p} · {s}") }).collect();
            let text = clip(
                &format!("{ctx}\nsymbols: {}\ncategory: {} bottlenecks: {}\n{}\ntraining use: {}\neffect: {}\npitfalls: {}", syms.join("; "), ystr(&t["category"]), ystr(&t["bottlenecks"]), excerpt, ystr(&t["training_use"]), ystr(&t["effect"]), ystr(&t["pitfalls"])),
                1800,
            );
            let snip = if !excerpt.trim().is_empty() { excerpt.lines().filter(|l| !l.trim().is_empty()).take(3).map(str::trim).collect::<Vec<_>>().join(" ⏎ ") } else { syms.first().cloned().unwrap_or_default() };
            let src = if crate::model::is_url(&path) {
                path.trim().to_string()
            } else if commit.is_empty() || path.is_empty() || !url.contains("github.com") {
                format!("{rel} ({repo}@{c7}:{path})")
            } else {
                crate::model::blob_url(&repo, &Some(commit.clone()), &path)
            };
            out.push(Chunk { id: format!("{tid}@{repo}"), kind: "evidence", tech: tid.clone(), summary: clip(&one_line(&name), 160), snippet: clip(&snip, 240), source: src, title: if name.trim().is_empty() { repo.clone() } else { clip(&one_line(&name), 200) }, text, active: true });
        }
    }
    let titles: HashMap<String, String> = out.iter().filter(|c| c.kind == "technique").map(|c| (c.tech.clone(), c.summary.clone())).collect();
    let tags: HashMap<String, String> = out
        .iter()
        .filter(|c| c.kind == "technique")
        .map(|c| (c.tech.clone(), c.text.lines().filter(|l| l.starts_with("- Category:") || l.starts_with("- Bottleneck:")).map(|l| l.replace('`', "")).collect::<Vec<_>>().join("\n")))
        .collect();
    let mut names: Vec<(String, String)> = out.iter().filter(|c| c.kind == "evidence" && !c.tech.is_empty()).map(|c| (c.tech.clone(), c.summary.clone())).collect();
    names.sort();
    names.dedup();
    let mut k: HashMap<String, usize> = HashMap::new();
    for (tid, name) in names {
        let Some(canon) = titles.get(&tid) else { continue };
        if name.trim().is_empty() || name == *canon {
            continue;
        }
        let n = k.entry(tid.clone()).or_default();
        *n += 1;
        out.push(Chunk {
            id: format!("{tid}~{n}"),
            kind: "technique",
            tech: tid.clone(),
            summary: canon.clone(),
            snippet: clip(&name, 220),
            source: format!("ontology/techniques/{tid}.md"),
            title: name.clone(),
            text: format!("{} — {canon}\n{}", tid.replace('-', " "), tags.get(&tid).cloned().unwrap_or_default()),
            active: true,
        });
    }
    if let Ok(rd) = std::fs::read_dir(root.join("ontology/cards/placement")) {
        let mut files: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().map(|x| x == "yaml").unwrap_or(false)).collect();
        files.sort();
        for f in files {
            let card = f.file_stem().unwrap().to_string_lossy().to_string();
            let y: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(&f).map_err(|e| e.to_string())?).unwrap_or(serde_yaml::Value::Null);
            for p in y.as_sequence().into_iter().flatten() {
                let tid = ystr(&p["id"]);
                let place = ystr(&p["place"]);
                let note = ystr(&p["note"]);
                let text = format!("placement of technique {tid} in module card {card}: {place}. {note}");
                out.push(Chunk { id: format!("{tid}#{card}"), kind: "card", tech: tid, summary: format!("{card} card → {place}"), snippet: clip(&note, 200), source: format!("ontology/cards/placement/{card}.yaml"), title: format!("{card} card"), text, active: place != "none" && place != "v2" });
            }
        }
    }
    if let Ok(rd) = std::fs::read_dir(root.join("analyses")) {
        let mut files: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().map(|x| x == "md").unwrap_or(false)).collect();
        files.sort();
        for f in files {
            let stem = f.file_stem().unwrap().to_string_lossy().to_string();
            let repo = stem.replacen("__", "/", 1);
            let body = std::fs::read_to_string(&f).map_err(|e| e.to_string())?;
            let mut sections: Vec<(String, String)> = Vec::new();
            for line in body.lines() {
                if let Some(h) = line.strip_prefix("## ") {
                    sections.push((h.trim().to_string(), String::new()));
                } else if let Some(last) = sections.last_mut() {
                    last.1.push_str(line);
                    last.1.push('\n');
                }
            }
            for (n, (head, text)) in sections.into_iter().enumerate() {
                if text.trim().is_empty() { continue; }
                let title = format!("{repo} — {head}");
                out.push(Chunk { id: format!("{stem}#{n}"), kind: "note", tech: String::new(), summary: clip(&title, 160), snippet: clip(&one_line(&strip_links(&text)), 240), source: format!("analyses/{stem}.md"), title, text: clip(&strip_links(&text), 4000), active: true });
            }
        }
    }
    Ok(out)
}


fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7f_ffff;
    if exp >= 31 {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - exp) as u32;
        let mut h = (m >> shift) as u16;
        if (m >> (shift - 1)) & 1 == 1 && ((m & ((1 << (shift - 1)) - 1)) != 0 || h & 1 == 1) {
            h += 1;
        }
        return sign | h;
    }
    let mut h = sign | ((exp as u16) << 10) | (man >> 13) as u16;
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    h
}
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

pub struct Index {
    pub dim: usize,
    pub model: String,
    pub vecs: HashMap<u64, Vec<u16>>,
}
impl Index {
    pub fn load(p: &Path) -> Result<Index, String> {
        let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
        if b.len() < 20 || &b[..8] != MAGIC {
            return Err(format!("{}: not a tfa embedding index", p.display()));
        }
        let u32at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        let (dim, n, ml) = (u32at(8), u32at(12), u32at(16));
        let model = String::from_utf8_lossy(&b[20..20 + ml]).to_string();
        let mut o = 20 + ml;
        let hashes: Vec<u64> = (0..n).map(|i| u64::from_le_bytes(b[o + 8 * i..o + 8 * i + 8].try_into().unwrap())).collect();
        o += 8 * n;
        if b.len() < o + n * dim * 2 {
            return Err("index truncated".into());
        }
        let mut vecs = HashMap::with_capacity(n);
        for (i, h) in hashes.into_iter().enumerate() {
            let s = &b[o + i * dim * 2..o + (i + 1) * dim * 2];
            vecs.insert(h, s.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect());
        }
        Ok(Index { dim, model, vecs })
    }
    pub fn save(&self, p: &Path, order: &[u64]) -> Result<(), String> {
        let mut b = Vec::new();
        b.extend_from_slice(MAGIC);
        b.extend((self.dim as u32).to_le_bytes());
        b.extend((order.len() as u32).to_le_bytes());
        b.extend((self.model.len() as u32).to_le_bytes());
        b.extend(self.model.as_bytes());
        for h in order {
            b.extend(h.to_le_bytes());
        }
        for h in order {
            for x in &self.vecs[h] {
                b.extend(x.to_le_bytes());
            }
        }
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
        }
        let tmp = p.with_extension("tmp");
        std::fs::write(&tmp, b).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, p).map_err(|e| e.to_string())
    }
}

pub const MODEL_TAG: &str = "google/embeddinggemma-2 text 768 mean+l2 doc='title: {t} | text: {x}' max_len=512";

pub struct GpuLock(PathBuf);
impl GpuLock {
    pub fn take(root: &Path, wait_s: u64) -> Option<GpuLock> {
        let p = root.join(".gpu-lock");
        let t0 = std::time::Instant::now();
        let mut said = false;
        loop {
            if std::fs::create_dir(&p).is_ok() {
                return Some(GpuLock(p));
            }
            if t0.elapsed().as_secs() >= wait_s {
                return None;
            }
            if !said {
                eprintln!("waiting for {} ...", p.display());
                said = true;
            }
            std::thread::sleep(std::time::Duration::from_secs(5));
        }
    }
}
impl Drop for GpuLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir(&self.0);
    }
}

pub fn index(root: &Path, model_dir: Option<PathBuf>, full: bool) -> Result<Outcome, String> {
    let t0 = std::time::Instant::now();
    let dir = model_dir.unwrap_or_else(fta_embed::default_model_dir);
    let cs = chunks(root)?;
    let ip = root.join(INDEX_REL);
    let mut idx = match Index::load(&ip) {
        Ok(i) if !full && i.model == MODEL_TAG => i,
        _ => Index { dim: 768, model: MODEL_TAG.into(), vecs: HashMap::new() },
    };
    let order: Vec<u64> = cs.iter().map(|c| c.hash()).collect();
    let mut todo: Vec<usize> = Vec::new();
    let mut seen = HashSet::new();
    for (i, h) in order.iter().enumerate() {
        if !idx.vecs.contains_key(h) && seen.insert(*h) {
            todo.push(i);
        }
    }
    let reused = cs.len() - todo.len();
    let tk = fta_embed::tok::Tokenizer::from_file(&dir.join("tokenizer.json")).map_err(|e| format!("{e} (model dir {}; set TFA_EMBED_MODEL)", dir.display()))?;
    let ids: Vec<Vec<u32>> = todo.iter().map(|&i| tk.encode(&cs[i].doc(), fta_embed::MAX_LEN)).collect();
    let ntok: usize = ids.iter().map(|v| v.len()).sum();
    let truncated = ids.iter().filter(|v| v.len() >= fta_embed::MAX_LEN).count();
    let mut device = "none".to_string();
    let mut embed_s = 0.0;
    if !todo.is_empty() {
        let w = fta_embed::model::Weights::load(&dir)?;
        let t1 = std::time::Instant::now();
        let embs: Vec<Vec<f32>> = if fta_embed::cuda_available() {
            let _lock = GpuLock::take(root, 3600).ok_or("GPU lock .gpu-lock held for an hour; try later")?;
            let (e, d) = fta_embed::embed_gpu(&w, &ids)?;
            device = d;
            e
        } else {
            device = "cpu".into();
            ids.iter().map(|s| w.st.bf16_rows(fta_embed::model::EMBED, s).map(|r| fta_embed::cpu::embed_one(&w, &r))).collect::<Result<_, _>>()?
        };
        embed_s = t1.elapsed().as_secs_f64();
        for (k, &i) in todo.iter().enumerate() {
            idx.vecs.insert(order[i], embs[k].iter().map(|&x| f32_to_f16(x)).collect());
        }
    }
    let mut uniq = Vec::new();
    let mut s2 = HashSet::new();
    for h in &order {
        if s2.insert(*h) {
            uniq.push(*h);
        }
    }
    idx.vecs.retain(|h, _| s2.contains(h));
    idx.save(&ip, &uniq)?;
    let bytes = std::fs::metadata(&ip).map(|m| m.len()).unwrap_or(0);
    let by_kind = |k: &str| cs.iter().filter(|c| c.kind == k).count();
    let data = json!({"index": INDEX_REL, "chunks": cs.len(), "technique": by_kind("technique"), "evidence": by_kind("evidence"), "card": by_kind("card"), "note": by_kind("note"),
        "embedded": todo.len(), "reused": reused, "tokens_embedded": ntok, "truncated_at_512": truncated, "device": device, "embed_seconds": embed_s,
        "chunks_per_s": if embed_s > 0.0 { todo.len() as f64 / embed_s } else { 0.0 }, "bytes": bytes, "total_seconds": t0.elapsed().as_secs_f64()});
    let text = format!(
        "indexed {} chunks ({} technique, {} evidence, {} card, {} note): embedded {} ({} tokens, {} truncated at 512) on {} in {:.1}s, reused {}; {} ({:.1} MB fp16)",
        cs.len(), by_kind("technique"), by_kind("evidence"), by_kind("card"), by_kind("note"), todo.len(), ntok, truncated, device, embed_s, reused, INDEX_REL, bytes as f64 / 1e6
    );
    Ok(Outcome::new("pass", data, text))
}


pub struct Searcher {
    pub cs: Vec<Chunk>,
        dense: Option<Vec<Option<Vec<f32>>>>,
    stale: usize,
    pub notes: Vec<String>,
    model_dir: PathBuf,
    tk: Option<fta_embed::tok::Tokenizer>,
    weights: Option<fta_embed::model::Weights>,
        pub include_inactive: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Exact,
    Dense,
        Auto,
}

impl Searcher {
    pub fn open(root: &Path, want_dense: bool) -> Result<Searcher, String> {
        let cs = chunks(root)?;
        let mut s = Searcher { cs, dense: None, stale: 0, notes: vec![], model_dir: fta_embed::default_model_dir(), tk: None, weights: None, include_inactive: false };
        if !want_dense {
            return Ok(s);
        }
        match Index::load(&root.join(INDEX_REL)) {
            Ok(ix) if ix.model == MODEL_TAG => {
                let v: Vec<Option<Vec<f32>>> = s.cs.iter().map(|c| ix.vecs.get(&c.hash()).map(|h| h.iter().map(|&x| f16_to_f32(x)).collect())).collect();
                s.stale = v.iter().filter(|x| x.is_none()).count();
                if s.stale > 0 {
                    s.notes.push(format!("{} chunks changed since the index was built (not searchable by dense until you run `tfa onto index`)", s.stale));
                }
                s.dense = Some(v);
            }
            Ok(_) => s.notes.push("index built with another model tag: dense search off, exact matches only (run `tfa onto index --full`)".into()),
            Err(e) => s.notes.push(format!("no embedding index at {} ({e}): exact matches only; run `tfa onto index`", INDEX_REL)),
        }
        if s.dense.is_some() {
            match fta_embed::tok::Tokenizer::from_file(&s.model_dir.join("tokenizer.json")).and_then(|t| fta_embed::model::Weights::load(&s.model_dir).map(|w| (t, w))) {
                Ok((t, w)) => {
                    s.tk = Some(t);
                    s.weights = Some(w);
                }
                Err(e) => {
                    s.notes.push(format!("embedding model unavailable ({e}; expected at {} or $TFA_EMBED_MODEL): exact matches only; put the model there, then `tfa onto index`", s.model_dir.display()));
                    s.dense = None;
                }
            }
        }
        Ok(s)
    }
    pub fn closest_techniques(&self, qv: &[f32], k: usize) -> Vec<(String, f32, String)> {
        let Some(d) = &self.dense else { return vec![] };
        let placed: std::collections::HashSet<&str> = self.cs.iter().filter(|c| c.kind == "card" && c.active).map(|c| c.tech.as_str()).collect();
        let title: HashMap<&str, &str> = self.cs.iter().filter(|c| c.kind == "technique").map(|c| (c.tech.as_str(), c.summary.as_str())).collect();
        let mut best: HashMap<String, (f32, usize)> = HashMap::new();
        for (i, c) in self.cs.iter().enumerate() {
            if !c.active || c.tech.is_empty() || !placed.is_empty() && !placed.contains(c.tech.as_str()) {
                continue;
            }
            if let Some(v) = &d[i] {
                let sc: f32 = v.iter().zip(qv).map(|(a, b)| a * b).sum();
                let e = best.entry(c.tech.clone()).or_insert((f32::MIN, i));
                if sc > e.0 {
                    *e = (sc, i);
                }
            }
        }
        let mut v: Vec<(String, f32, String)> = best.into_iter().map(|(t, (sc, i))| {
            let d = title.get(t.as_str()).filter(|x| !x.is_empty()).map(|x| x.to_string()).unwrap_or_else(|| self.cs[i].snippet.clone());
            (t, sc, d)
        }).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        v.truncate(k);
        v
    }
    pub fn dense_ready(&self) -> bool {
        self.dense.is_some() && self.weights.is_some()
    }
    pub fn embed_query(&self, q: &str) -> Option<Vec<f32>> {
        let (tk, w) = (self.tk.as_ref()?, self.weights.as_ref()?);
        let ids = tk.encode(&fta_embed::query_prompt(q), fta_embed::MAX_LEN);
        let rows = w.st.bf16_rows(fta_embed::model::EMBED, &ids).ok()?;
        Some(fta_embed::cpu::embed_one(w, &rows))
    }

    fn exact(&self, q: &str, allowed: &[usize]) -> Vec<usize> {
        let ql = q.trim().to_lowercase();
        let toks: Vec<&str> = ql.split(|c: char| c.is_whitespace() || c == ',' || c == '`' || c == '"' || c == '\'').filter(|t| t.len() >= 3).collect();
        let mut hits: Vec<(u8, usize)> = Vec::new();
        for &i in allowed {
            let c = &self.cs[i];
            let id = c.id.to_lowercase();
            let tech = c.tech.to_lowercase();
            let rank = if id == ql || (!tech.is_empty() && tech == ql) {
                0
            } else if toks.iter().any(|t| *t == id || (!tech.is_empty() && *t == tech) || (t.contains('/') && (c.title.to_lowercase() == *t || c.source.to_lowercase().contains(t)))) {
                1
            } else {
                continue;
            };
            let kind_rank = match c.kind {
                "technique" => 0,
                "evidence" => 1,
                _ => 2,
            };
            hits.push((rank * 3 + kind_rank, i));
        }
        hits.sort();
        hits.into_iter().map(|h| h.1).collect()
    }

        pub fn rank(&self, q: &str, kind: Option<&str>, mode: Mode, qvec: Option<&[f32]>) -> Vec<(usize, f32, Vec<&'static str>)> {
        let allowed: Vec<usize> = (0..self.cs.len()).filter(|&i| (self.include_inactive || self.cs[i].active) && kind.map(|k| self.cs[i].kind == k).unwrap_or(true)).collect();
        let exact = if matches!(mode, Mode::Exact | Mode::Auto) { self.exact(q, &allowed) } else { vec![] };
        let mut dense: Vec<(usize, f32)> = Vec::new();
        if matches!(mode, Mode::Dense | Mode::Auto) {
            if let (Some(d), Some(qv)) = (&self.dense, qvec) {
                dense = allowed.iter().filter_map(|&i| d[i].as_ref().map(|v| (i, v.iter().zip(qv).map(|(a, b)| a * b).sum::<f32>()))).collect();
                dense.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
                dense.truncate(DEPTH);
            }
        }
        let mut out: Vec<(usize, f32, Vec<&'static str>)> = exact.iter().map(|&i| (i, f32::INFINITY, vec!["exact"])).collect();
        let ex: HashSet<usize> = exact.into_iter().collect();
        out.extend(dense.into_iter().filter(|(i, _)| !ex.contains(i)).map(|(i, sc)| (i, sc, vec!["dense"])));
        out
    }
}

pub fn group(cs: &[Chunk], ranked: Vec<(usize, f32, Vec<&'static str>)>, per_chunk: bool) -> Vec<(usize, f32, Vec<&'static str>, usize)> {
    let mut groups: Vec<(usize, f32, Vec<&'static str>, usize)> = Vec::new();
    let mut at: HashMap<String, usize> = HashMap::new();
    for (i, sc, m) in ranked {
        let key = if per_chunk || cs[i].tech.is_empty() { format!("chunk:{}", cs[i].id) } else { cs[i].tech.clone() };
        match at.get(&key) {
            Some(&g) => groups[g].3 += 1,
            None => {
                at.insert(key, groups.len());
                groups.push((i, sc, m, 0));
            }
        }
    }
    groups
}

pub fn search(root: &Path, q: &str, k: usize, kind: Option<&str>, mode: Mode) -> Result<Outcome, String> {
    search_opts(root, q, k, kind, mode, false, false)
}

pub fn search_opts(root: &Path, q: &str, k: usize, kind: Option<&str>, mode: Mode, include_inactive: bool, per_chunk: bool) -> Result<Outcome, String> {
    let t0 = std::time::Instant::now();
    if let Some(kd) = kind {
        if !["technique", "evidence", "card", "note"].contains(&kd) {
            return Err(format!("--kind {kd}: expected technique | evidence | card | note"));
        }
    }
    let mut s = Searcher::open(root, mode != Mode::Exact)?;
    s.include_inactive = include_inactive;
    let qv = if s.dense_ready() { s.embed_query(q) } else { None };
    let mut notes = s.notes.clone();
    let dense_off = qv.is_none() && mode != Mode::Exact;
    if dense_off {
        notes.push(format!(
            "dense search unavailable: exact id/path matches only. For semantic ranking run `tfa onto index` (index at {INDEX_REL}); the model is expected at {} (or $TFA_EMBED_MODEL)",
            s.model_dir.display()
        ));
    }
    let ranked = s.rank(q, kind, mode, qv.as_deref());
    let groups = group(&s.cs, ranked, per_chunk);
    let hits: Vec<J> = groups
        .iter()
        .take(k)
        .enumerate()
        .map(|(r, (i, sc, m, more))| {
            let c = &s.cs[*i];
            json!({"rank": r + 1, "id": c.id, "kind": c.kind, "technique": c.tech, "summary": c.summary, "snippet": c.snippet, "source": c.source,
                "score": if sc.is_finite() { (*sc * 1e4).round() / 1e4 } else { 1.0 }, "match": m, "more": more})
        })
        .collect();
    let used = match (mode, dense_off) {
        (Mode::Auto, false) => "exact + dense",
        (Mode::Auto, true) => "exact only (no dense model/index)",
        (Mode::Exact, _) => "exact",
        (Mode::Dense, false) => "dense",
        (Mode::Dense, true) => "dense (unavailable: no hits)",
    };
    let mut text = String::new();
    for h in &hits {
        let more = h["more"].as_u64().unwrap_or(0);
        text.push_str(&format!(
            "{}. [{}] {}  — {}{}\n   {}\n   {}\n",
            h["rank"], h["kind"].as_str().unwrap_or(""), h["id"].as_str().unwrap_or(""), h["summary"].as_str().unwrap_or(""),
            if more > 0 { format!("  (+{more} more on this technique)") } else { String::new() },
            h["snippet"].as_str().unwrap_or(""), h["source"].as_str().unwrap_or("")
        ));
    }
    if hits.is_empty() {
        text.push_str("no hits\n");
    }
    for n in &notes {
        text.push_str(&format!("note: {n}\n"));
    }
    text.push_str(&format!("({used}, {:.2}s)", t0.elapsed().as_secs_f64()));
    Ok(Outcome::new("pass", json!({"query": q, "mode": used, "hits": hits, "notes": notes, "seconds": t0.elapsed().as_secs_f64()}), text))
}


pub fn eval(root: &Path, queries: &Path) -> Result<Outcome, String> {
    eval_opts(root, queries, false)
}

pub fn eval_opts(root: &Path, queries: &Path, include_inactive: bool) -> Result<Outcome, String> {
    let y: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(queries).map_err(|e| format!("{}: {e}", queries.display()))?).map_err(|e| e.to_string())?;
    let qs: Vec<(String, Vec<String>)> = y.as_sequence().ok_or("expected a list")?.iter().map(|e| (ystr(&e["q"]), e["expect"].as_sequence().map(|s| s.iter().map(ystr).collect()).unwrap_or_default())).collect();
    let mut s = Searcher::open(root, true)?;
    s.include_inactive = include_inactive;
    let known: HashSet<&str> = s.cs.iter().filter(|c| c.kind == "technique").map(|c| c.id.as_str()).collect();
    for (q, ex) in &qs {
        for e in ex {
            if !known.contains(e.as_str()) {
                return Err(format!("query {q:?}: expected id {e} is not a technique"));
            }
        }
    }
    let t0 = std::time::Instant::now();
    let qv: Vec<Option<Vec<f32>>> = qs.iter().map(|(q, _)| s.embed_query(q)).collect();
    let q_s = t0.elapsed().as_secs_f64() / qs.len().max(1) as f64;
    let mut rows = Vec::new();
    let mut text = format!("{} queries, dense {}; query embed {:.2}s each (CPU)\n", qs.len(), if s.dense_ready() { "on" } else { "OFF" }, q_s);
    text.push_str("scope       mode     R@1    R@5    R@10   MRR@10\n");
    let mut per_query = Vec::new();
    for scope in [None, Some("technique")] {
        for (mode, mn) in [(Mode::Exact, "exact"), (Mode::Dense, "dense"), (Mode::Auto, "auto")] {
            let (mut r1, mut r5, mut r10, mut mrr) = (0f64, 0f64, 0f64, 0f64);
            for (qi, (q, ex)) in qs.iter().enumerate() {
                let ranked = group(&s.cs, s.rank(q, scope, mode, qv[qi].as_deref()), false);
                let mut techs: Vec<&str> = Vec::new();
                for (i, _, _, _) in &ranked {
                    let t = s.cs[*i].tech.as_str();
                    if !t.is_empty() && !techs.contains(&t) {
                        techs.push(t);
                    }
                    if techs.len() >= 10 {
                        break;
                    }
                }
                let pos = techs.iter().position(|t| ex.iter().any(|e| e == t));
                if let Some(p) = pos {
                    r1 += (p < 1) as u8 as f64;
                    r5 += (p < 5) as u8 as f64;
                    r10 += 1.0;
                    mrr += 1.0 / (p as f64 + 1.0);
                }
                if scope.is_none() && mode == Mode::Auto {
                    per_query.push(json!({"q": q, "expect": ex, "rank": pos.map(|p| p + 1), "top3": techs.iter().take(3).collect::<Vec<_>>()}));
                }
            }
            let n = qs.len().max(1) as f64;
            let sc = scope.unwrap_or("all");
            text.push_str(&format!("{sc:<11} {mn:<7} {:>5.2}  {:>5.2}  {:>5.2}  {:>5.3}\n", r1 / n, r5 / n, r10 / n, mrr / n));
            rows.push(json!({"scope": sc, "mode": mn, "recall@1": r1 / n, "recall@5": r5 / n, "recall@10": r10 / n, "mrr@10": mrr / n}));
        }
    }
    for n in &s.notes {
        text.push_str(&format!("note: {n}\n"));
    }
    Ok(Outcome::new("pass", json!({"queries": qs.len(), "dense": s.dense_ready(), "query_embed_seconds": q_s, "results": rows, "per_query": per_query}), text))
}
