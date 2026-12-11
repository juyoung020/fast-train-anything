//! `tfa onto index|search|eval`: semantic + lexical search over the ontology and its evidence.
//!
//! Chunks (deterministic, rebuilt from the ontology files on every call):
//! * `technique`: one per ontology/techniques/<id>.md (title, category/bottlenecks, uses, pitfalls)
//! * `evidence`: one per technique entry of ontology/repos/*.yaml, prefixed with a context line
//!   `evidence for technique <id> (<name>) from <repo>@<commit>, <path>`; plus one repo-summary chunk
//! * `card`: one per placement in ontology/cards/placement/*.yaml
//!
//! Ranking (default `auto`): exact id / repo / path match first, then EmbeddingGemma 2 dense
//! cosine; BM25 when dense is unavailable. `hybrid` (RRF k = 60 of BM25 + dense) and `bm25` stay as
//! modes; on evals/onto_search/queries.yaml hybrid ranked below dense alone. The dense side needs `ontology/search/embeddings.bin` (built
//! once by `tfa onto index`, shipped with the plugin, re-embedding only chunks whose content hash
//! changed) and the model (query embedded on the CPU: no GPU, no lock). Missing model or index ->
//! BM25 + exact only, said in `notes`.
use crate::unit::Outcome;
use serde_json::{json, Value as J};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

pub const INDEX_REL: &str = "ontology/search/embeddings.bin";
const MAGIC: &[u8; 8] = b"TFAEMB01";
const RRF_K: f32 = 60.0;
const DEPTH: usize = 200;

#[derive(Clone, Debug)]
pub struct Chunk {
    pub id: String,
    pub kind: &'static str,
    /// technique id this chunk is about (empty for repo summaries)
    pub tech: String,
    pub summary: String,
    pub snippet: String,
    pub source: String,
    /// text embedded (after the document prompt) and indexed by BM25
    pub title: String,
    pub text: String,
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
/// `[text](url)` -> `text`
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
    let mut out = Vec::new();
    // techniques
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
            if t.is_empty() || t.starts_with("- 근거:") {
                continue;
            }
            if snippet.is_empty() && t.starts_with("- 학습에 쓰는 법:") {
                snippet = t.trim_start_matches("- 학습에 쓰는 법:").trim().to_string();
            }
            body.push(t.to_string());
        }
        if snippet.is_empty() {
            snippet = body.iter().find(|l| l.starts_with("- 효과:")).cloned().unwrap_or_default();
        }
        let text = clip(&format!("{id}\n{}", body.join("\n")), 1600);
        out.push(Chunk { id: id.clone(), kind: "technique", tech: id.clone(), summary: title.clone(), snippet: clip(&one_line(&snippet), 220), source: format!("ontology/techniques/{id}.md"), title, text });
    }
    // evidence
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
            let src = if url.is_empty() || path.is_empty() { format!("{rel} ({repo}@{c7}:{path})") } else { format!("{url}/blob/{commit}/{path}") };
            out.push(Chunk { id: format!("{tid}@{repo}"), kind: "evidence", tech: tid, summary: clip(&one_line(&name), 160), snippet: clip(&snip, 240), source: src, title: repo.clone(), text });
        }
    }
    // placement cards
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
                out.push(Chunk { id: format!("{tid}#{card}"), kind: "card", tech: tid, summary: format!("{card} card → {place}"), snippet: clip(&note, 200), source: format!("ontology/cards/placement/{card}.yaml"), title: format!("{card} card"), text });
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------- BM25

fn is_hangul(c: char) -> bool {
    ('\u{AC00}'..='\u{D7A3}').contains(&c) || ('\u{3130}'..='\u{318F}').contains(&c)
}
/// lowercase alnum runs; Hangul runs also as character bigrams (particles stick to Korean words).
pub fn terms(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let lower = s.to_lowercase();
    let mut cur = String::new();
    let flush = |cur: &mut String, out: &mut Vec<String>| {
        if cur.is_empty() {
            return;
        }
        let cs: Vec<char> = cur.chars().collect();
        if cs.iter().any(|&c| is_hangul(c)) {
            if cs.len() == 1 {
                out.push(cur.clone());
            }
            for w in cs.windows(2) {
                out.push(w.iter().collect());
            }
        } else {
            out.push(cur.clone());
        }
        cur.clear();
    };
    for c in lower.chars() {
        if c.is_alphanumeric() {
            if !cur.is_empty() && (is_hangul(c) != cur.chars().last().map(is_hangul).unwrap_or(false)) {
                flush(&mut cur, &mut out);
            }
            cur.push(c);
        } else {
            flush(&mut cur, &mut out);
        }
    }
    flush(&mut cur, &mut out);
    out
}

pub struct Bm25 {
    postings: HashMap<String, Vec<(u32, u16)>>,
    len: Vec<f32>,
    avg: f32,
}
impl Bm25 {
    pub fn new(docs: &[String]) -> Bm25 {
        let mut postings: HashMap<String, Vec<(u32, u16)>> = HashMap::new();
        let mut len = Vec::with_capacity(docs.len());
        for (i, d) in docs.iter().enumerate() {
            let ts = terms(d);
            len.push(ts.len() as f32);
            let mut tf: HashMap<String, u16> = HashMap::new();
            for t in ts {
                *tf.entry(t).or_default() += 1;
            }
            for (t, c) in tf {
                postings.entry(t).or_default().push((i as u32, c));
            }
        }
        let avg = len.iter().sum::<f32>() / len.len().max(1) as f32;
        Bm25 { postings, len, avg }
    }
    pub fn score(&self, q: &str) -> Vec<f32> {
        let (k1, b) = (1.2f32, 0.75f32);
        let n = self.len.len() as f32;
        let mut s = vec![0f32; self.len.len()];
        let mut seen = HashSet::new();
        for t in terms(q) {
            if !seen.insert(t.clone()) {
                continue;
            }
            if let Some(p) = self.postings.get(&t) {
                let idf = ((n - p.len() as f32 + 0.5) / (p.len() as f32 + 0.5) + 1.0).ln();
                for &(d, tf) in p {
                    let tf = tf as f32;
                    s[d as usize] += idf * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * self.len[d as usize] / self.avg));
                }
            }
        }
        s
    }
}

// ---------------------------------------------------------------- index file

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

/// Repo GPU lock: mkdir <root>/.gpu-lock, waiting while another job holds it.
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
    let data = json!({"index": INDEX_REL, "chunks": cs.len(), "technique": by_kind("technique"), "evidence": by_kind("evidence"), "card": by_kind("card"),
        "embedded": todo.len(), "reused": reused, "tokens_embedded": ntok, "truncated_at_512": truncated, "device": device, "embed_seconds": embed_s,
        "chunks_per_s": if embed_s > 0.0 { todo.len() as f64 / embed_s } else { 0.0 }, "bytes": bytes, "total_seconds": t0.elapsed().as_secs_f64()});
    let text = format!(
        "indexed {} chunks ({} technique, {} evidence, {} card): embedded {} ({} tokens, {} truncated at 512) on {} in {:.1}s, reused {}; {} ({:.1} MB fp16)",
        cs.len(), by_kind("technique"), by_kind("evidence"), by_kind("card"), todo.len(), ntok, truncated, device, embed_s, reused, INDEX_REL, bytes as f64 / 1e6
    );
    Ok(Outcome::new("pass", data, text))
}

// ---------------------------------------------------------------- search

pub struct Searcher {
    pub cs: Vec<Chunk>,
    bm: Bm25,
    /// dense vectors aligned with cs (None when the chunk is not in the index)
    dense: Option<Vec<Option<Vec<f32>>>>,
    stale: usize,
    pub notes: Vec<String>,
    model_dir: PathBuf,
    tk: Option<fta_embed::tok::Tokenizer>,
    weights: Option<fta_embed::model::Weights>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Exact,
    Bm25,
    Dense,
    Hybrid,
    /// default: exact first, then dense (BM25 when dense is unavailable). Chosen from
    /// evals/onto_search: RRF with BM25 ranked below dense alone.
    Auto,
}

impl Searcher {
    pub fn open(root: &Path, want_dense: bool) -> Result<Searcher, String> {
        let cs = chunks(root)?;
        let bm = Bm25::new(&cs.iter().map(|c| format!("{}\n{}\n{}", c.id, c.title, c.text)).collect::<Vec<_>>());
        let mut s = Searcher { cs, bm, dense: None, stale: 0, notes: vec![], model_dir: fta_embed::default_model_dir(), tk: None, weights: None };
        if !want_dense {
            return Ok(s);
        }
        match Index::load(&root.join(INDEX_REL)) {
            Ok(ix) if ix.model == MODEL_TAG => {
                let v: Vec<Option<Vec<f32>>> = s.cs.iter().map(|c| ix.vecs.get(&c.hash()).map(|h| h.iter().map(|&x| f16_to_f32(x)).collect())).collect();
                s.stale = v.iter().filter(|x| x.is_none()).count();
                if s.stale > 0 {
                    s.notes.push(format!("{} chunks changed since the index was built (BM25 only for them; run `tfa onto index`)", s.stale));
                }
                s.dense = Some(v);
            }
            Ok(_) => s.notes.push("index built with another model tag: dense search off (run `tfa onto index --full`)".into()),
            Err(e) => s.notes.push(format!("no embedding index ({e}): BM25 + exact only; run `tfa onto index`")),
        }
        if s.dense.is_some() {
            match fta_embed::tok::Tokenizer::from_file(&s.model_dir.join("tokenizer.json")).and_then(|t| fta_embed::model::Weights::load(&s.model_dir).map(|w| (t, w))) {
                Ok((t, w)) => {
                    s.tk = Some(t);
                    s.weights = Some(w);
                }
                Err(e) => {
                    s.notes.push(format!("embedding model unavailable ({e}; expected at {} or $TFA_EMBED_MODEL): BM25 + exact only", s.model_dir.display()));
                    s.dense = None;
                }
            }
        }
        Ok(s)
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

    /// Ranked chunk indices with per-chunk match labels.
    pub fn rank(&self, q: &str, kind: Option<&str>, mode: Mode, qvec: Option<&[f32]>) -> Vec<(usize, f32, Vec<&'static str>)> {
        let allowed: Vec<usize> = (0..self.cs.len()).filter(|&i| kind.map(|k| self.cs[i].kind == k).unwrap_or(true)).collect();
        let mode = match mode {
            Mode::Auto if qvec.is_some() && self.dense.is_some() => Mode::Auto,
            Mode::Auto => Mode::Hybrid, // exact + bm25 (dense side contributes nothing without a query vector)
            m => m,
        };
        let exact = if matches!(mode, Mode::Exact | Mode::Hybrid | Mode::Auto) { self.exact(q, &allowed) } else { vec![] };
        let mut fused: HashMap<usize, (f32, Vec<&'static str>)> = HashMap::new();
        let top = |scores: Vec<(usize, f32)>| -> Vec<(usize, f32)> {
            let mut v: Vec<(usize, f32)> = scores.into_iter().filter(|x| x.1 > 0.0 || x.1.is_finite() && x.1 != 0.0).collect();
            v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            v.truncate(DEPTH);
            v
        };
        if mode == Mode::Bm25 || mode == Mode::Hybrid {
            let s = self.bm.score(q);
            for (r, (i, _)) in top(allowed.iter().map(|&i| (i, s[i])).collect()).into_iter().enumerate() {
                let e = fused.entry(i).or_insert((0.0, vec![]));
                e.0 += 1.0 / (RRF_K + r as f32 + 1.0);
                e.1.push("bm25");
            }
        }
        if matches!(mode, Mode::Dense | Mode::Hybrid | Mode::Auto) {
            if let (Some(d), Some(qv)) = (&self.dense, qvec) {
                let sc: Vec<(usize, f32)> = allowed.iter().filter_map(|&i| d[i].as_ref().map(|v| (i, 1.0 + v.iter().zip(qv).map(|(a, b)| a * b).sum::<f32>()))).collect();
                for (r, (i, _)) in top(sc).into_iter().enumerate() {
                    let e = fused.entry(i).or_insert((0.0, vec![]));
                    e.0 += 1.0 / (RRF_K + r as f32 + 1.0);
                    e.1.push("dense");
                }
            }
        }
        let mut out: Vec<(usize, f32, Vec<&'static str>)> = exact.iter().map(|&i| (i, f32::INFINITY, vec!["exact"])).collect();
        let ex: HashSet<usize> = exact.into_iter().collect();
        let mut rest: Vec<(usize, f32, Vec<&'static str>)> = fused.into_iter().filter(|(i, _)| !ex.contains(i)).map(|(i, (s, m))| (i, s, m)).collect();
        rest.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
        out.extend(rest);
        out
    }
}

pub fn search(root: &Path, q: &str, k: usize, kind: Option<&str>, mode: Mode) -> Result<Outcome, String> {
    let t0 = std::time::Instant::now();
    if let Some(kd) = kind {
        if !["technique", "evidence", "card"].contains(&kd) {
            return Err(format!("--kind {kd}: expected technique | evidence | card"));
        }
    }
    let s = Searcher::open(root, mode != Mode::Bm25 && mode != Mode::Exact)?;
    let qv = if s.dense_ready() { s.embed_query(q) } else { None };
    let mut notes = s.notes.clone();
    let eff = if qv.is_none() && matches!(mode, Mode::Dense | Mode::Auto) {
        notes.push("dense unavailable: exact + BM25 only".into());
        Mode::Hybrid
    } else {
        mode
    };
    let ranked = s.rank(q, kind, eff, qv.as_deref());
    let hits: Vec<J> = ranked
        .iter()
        .take(k)
        .enumerate()
        .map(|(r, (i, sc, m))| {
            let c = &s.cs[*i];
            json!({"rank": r + 1, "id": c.id, "kind": c.kind, "technique": c.tech, "summary": c.summary, "snippet": c.snippet, "source": c.source,
                "score": if sc.is_finite() { (*sc * 1e4).round() / 1e4 } else { 1.0 }, "match": m})
        })
        .collect();
    let used = match (eff, qv.is_some()) {
        (Mode::Auto, _) => "exact + dense",
        (Mode::Hybrid, true) => "hybrid (exact + bm25 + dense, rrf)",
        (Mode::Hybrid, false) => "exact + bm25 (dense unavailable)",
        (Mode::Dense, _) => "dense",
        (Mode::Bm25, _) => "bm25",
        (Mode::Exact, _) => "exact",
    };
    let mut text = String::new();
    for h in &hits {
        text.push_str(&format!(
            "{}. [{}] {}  — {}\n   {}\n   {}\n",
            h["rank"], h["kind"].as_str().unwrap_or(""), h["id"].as_str().unwrap_or(""), h["summary"].as_str().unwrap_or(""), h["snippet"].as_str().unwrap_or(""), h["source"].as_str().unwrap_or("")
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

// ---------------------------------------------------------------- eval

/// Labeled queries: YAML list of {q, expect: [technique ids]}. Technique-level ranking (each hit
/// mapped to its technique, first occurrence kept), recall@1/5/10 (any expected id) and MRR@10 per
/// mode, over all kinds and over --kind technique.
pub fn eval(root: &Path, queries: &Path) -> Result<Outcome, String> {
    let y: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(queries).map_err(|e| format!("{}: {e}", queries.display()))?).map_err(|e| e.to_string())?;
    let qs: Vec<(String, Vec<String>)> = y.as_sequence().ok_or("expected a list")?.iter().map(|e| (ystr(&e["q"]), e["expect"].as_sequence().map(|s| s.iter().map(ystr).collect()).unwrap_or_default())).collect();
    let s = Searcher::open(root, true)?;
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
        for (mode, mn) in [(Mode::Exact, "exact"), (Mode::Bm25, "bm25"), (Mode::Dense, "dense"), (Mode::Hybrid, "hybrid"), (Mode::Auto, "auto")] {
            let (mut r1, mut r5, mut r10, mut mrr) = (0f64, 0f64, 0f64, 0f64);
            for (qi, (q, ex)) in qs.iter().enumerate() {
                let ranked = s.rank(q, scope, mode, qv[qi].as_deref());
                let mut techs: Vec<&str> = Vec::new();
                for (i, _, _) in &ranked {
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
