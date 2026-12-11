//! Gemma BPE tokenizer read from `tokenizer.json` (HF `tokenizers` semantics for this model):
//! special added tokens split out of the raw text first; the rest normalized with
//! `' ' -> '▁'`; no effective pre-split (the Split-on-' ' pre-tokenizer never matches after the
//! normalizer); BPE over Unicode chars with merge ranks, `<0xHH>` byte fallback for chars not in the
//! vocab; `<bos> ... <eos>` template.
use std::collections::{BinaryHeap, HashMap};

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    /// (left id, right id) -> (rank, merged id)
    merges: HashMap<(u32, u32), (u32, u32)>,
    specials: Vec<(String, u32)>,
    byte_ids: [u32; 256],
    unk: u32,
    pub bos: u32,
    pub eos: u32,
}

impl Tokenizer {
    pub fn from_file(path: &std::path::Path) -> Result<Tokenizer, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let j: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("tokenizer.json: {e}"))?;
        let m = &j["model"];
        if m["type"] != "BPE" {
            return Err("tokenizer.json: expected a BPE model".into());
        }
        let vocab: HashMap<String, u32> = m["vocab"].as_object().ok_or("no vocab")?.iter().map(|(k, v)| (k.clone(), v.as_u64().unwrap_or(0) as u32)).collect();
        let mut merges = HashMap::with_capacity(600_000);
        for (rank, mg) in m["merges"].as_array().ok_or("no merges")?.iter().enumerate() {
            let (a, b) = match mg {
                serde_json::Value::Array(p) if p.len() == 2 => (p[0].as_str().unwrap_or(""), p[1].as_str().unwrap_or("")),
                serde_json::Value::String(s) => s.split_once(' ').unwrap_or((s, "")),
                _ => continue,
            };
            if let (Some(&ia), Some(&ib), Some(&im)) = (vocab.get(a), vocab.get(b), vocab.get(&format!("{a}{b}"))) {
                merges.entry((ia, ib)).or_insert((rank as u32, im));
            }
        }
        let mut specials: Vec<(String, u32)> = j["added_tokens"].as_array().map(|a| a.iter().filter(|t| t["special"] == true).filter_map(|t| Some((t["content"].as_str()?.to_string(), t["id"].as_u64()? as u32))).collect()).unwrap_or_default();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let mut byte_ids = [u32::MAX; 256];
        for (b, slot) in byte_ids.iter_mut().enumerate() {
            if let Some(&id) = vocab.get(&format!("<0x{b:02X}>")) {
                *slot = id;
            }
        }
        let unk = vocab.get("<unk>").copied().unwrap_or(3);
        let bos = vocab.get("<bos>").copied().ok_or("no <bos>")?;
        let eos = vocab.get("<eos>").copied().ok_or("no <eos>")?;
        Ok(Tokenizer { vocab, merges, specials, byte_ids, unk, bos, eos })
    }

    /// `<bos>` + tokens + `<eos>`, truncated to `max_len` total (keeps bos and eos).
    pub fn encode(&self, text: &str, max_len: usize) -> Vec<u32> {
        let mut out = vec![self.bos];
        let mut rest = text;
        while !rest.is_empty() {
            // earliest special occurrence (longest first on ties)
            let mut hit: Option<(usize, usize, u32)> = None;
            for (s, id) in &self.specials {
                if let Some(p) = rest.find(s.as_str()) {
                    if hit.map(|(hp, _, _)| p < hp).unwrap_or(true) {
                        hit = Some((p, s.len(), *id));
                    }
                }
            }
            match hit {
                Some((p, l, id)) => {
                    self.bpe(&rest[..p], &mut out);
                    out.push(id);
                    rest = &rest[p + l..];
                }
                None => {
                    self.bpe(rest, &mut out);
                    break;
                }
            }
        }
        if out.len() > max_len - 1 {
            out.truncate(max_len - 1);
        }
        out.push(self.eos);
        out
    }

    fn bpe(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let norm = text.replace(' ', "\u{2581}");
        let mut ids: Vec<u32> = Vec::with_capacity(norm.len());
        let mut buf = [0u8; 4];
        for ch in norm.chars() {
            let s = ch.encode_utf8(&mut buf);
            match self.vocab.get(&*s) {
                Some(&id) => ids.push(id),
                None => {
                    for b in s.bytes() {
                        let id = self.byte_ids[b as usize];
                        ids.push(if id == u32::MAX { self.unk } else { id });
                    }
                }
            }
        }
        // linked-list symbols + min-heap of (rank, position) like tokenizers' Word::merge_all
        let n = ids.len();
        let mut prev: Vec<isize> = (0..n as isize).map(|i| i - 1).collect();
        let mut next: Vec<isize> = (0..n as isize).map(|i| if i + 1 < n as isize { i + 1 } else { -1 }).collect();
        let mut alive = vec![true; n];
        let mut heap: BinaryHeap<std::cmp::Reverse<(u32, usize, u32, u32)>> = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>, i: usize, a: u32, b: u32| {
            if let Some(&(rank, _)) = self.merges.get(&(a, b)) {
                heap.push(std::cmp::Reverse((rank, i, a, b)));
            }
        };
        for i in 0..n.saturating_sub(1) {
            push(&mut heap, i, ids[i], ids[i + 1]);
        }
        while let Some(std::cmp::Reverse((_, i, a, b))) = heap.pop() {
            if !alive[i] || ids[i] != a {
                continue;
            }
            let j = next[i];
            if j < 0 || ids[j as usize] != b {
                continue;
            }
            let j = j as usize;
            let (_, merged) = self.merges[&(a, b)];
            ids[i] = merged;
            alive[j] = false;
            next[i] = next[j];
            if next[j] >= 0 {
                prev[next[j] as usize] = i as isize;
            }
            if prev[i] >= 0 {
                let p = prev[i] as usize;
                push(&mut heap, p, ids[p], ids[i]);
            }
            if next[i] >= 0 {
                let q = next[i] as usize;
                push(&mut heap, i, ids[i], ids[q]);
            }
        }
        let mut i = 0isize;
        while i >= 0 && (i as usize) < n {
            out.push(ids[i as usize]);
            i = next[i as usize];
        }
    }
}
