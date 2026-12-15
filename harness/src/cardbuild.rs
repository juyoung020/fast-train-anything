use crate::cards::buckets;
use crate::native_cli::MODULES;
use crate::placement_types::{load_placement, Place, Vocab};
use crate::util::Outcome;
use regex::Regex;
use serde::Deserialize;
use serde_json::{json, Value as J};
use serde_yaml::Value as Y;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const REF_MARK: &str = "\n## Reference (";

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct TechPick {
    pub id: String,
    pub when: String,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Decision {
    pub topic: String,
    pub rule: String,
    #[serde(default)]
    pub basic: Option<String>,
    pub techniques: Vec<TechPick>,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Brief {
    pub summary: String,
    pub decisions: Vec<Decision>,
    pub built_in: String,
    pub search: String,
}

pub fn load_briefs(root: &Path) -> Result<BTreeMap<String, Brief>, String> {
    let p = root.join("ontology/cards/briefs.yaml");
    let raw = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    serde_yaml::from_str(&raw).map_err(|e| format!("{}: {e}", p.display()))
}

fn backtick_words(s: &str) -> Vec<&str> {
    s.split('`').skip(1).step_by(2).collect()
}

pub fn validate_briefs(root: &Path, known: &BTreeSet<String>, card_map: &BTreeMap<String, Vec<String>>) -> Result<Vec<String>, String> {
    let briefs = load_briefs(root)?;
    let vocab = Vocab::load(&root.join("ontology/cards/vocab.yaml"))?;
    let mut errs = vec![];
    for m in MODULES {
        if !briefs.contains_key(*m) {
            errs.push(format!("briefs.yaml: missing module `{m}`"));
        }
    }
    for (m, b) in &briefs {
        if !MODULES.contains(&m.as_str()) {
            errs.push(format!("briefs.yaml: unknown module `{m}`"));
            continue;
        }
        if b.summary.trim().is_empty() {
            errs.push(format!("briefs.yaml/{m}: empty summary"));
        }
        if b.decisions.is_empty() {
            errs.push(format!("briefs.yaml/{m}: no decisions"));
        }
        let pl: BTreeMap<String, Place> = load_placement(&root.join(format!("ontology/cards/placement/{m}.yaml")))
            .map(|v| v.into_iter().map(|p| (p.id, p.place)).collect())
            .unwrap_or_default();
        for d in &b.decisions {
            if let Some(bk) = &d.basic {
                if !Regex::new(r"^B[1-9]$").unwrap().is_match(bk) {
                    errs.push(format!("briefs.yaml/{m}/{}: basic `{bk}` is not B1..B9", d.topic));
                }
            }
            if d.techniques.is_empty() || d.techniques.len() > 3 {
                errs.push(format!("briefs.yaml/{m}/{}: expected 1..=3 techniques, got {}", d.topic, d.techniques.len()));
            }
            for t in &d.techniques {
                if !known.contains(&t.id) {
                    errs.push(format!("briefs.yaml/{m}: unknown technique `{}`", t.id));
                } else if !card_map.get(&t.id).is_some_and(|ms| ms.iter().any(|x| MODULES.contains(&x.as_str()))) {
                    errs.push(format!("briefs.yaml/{m}: `{}` is on no module card", t.id));
                } else if matches!(pl.get(&t.id), Some(Place::None | Place::V2)) {
                    errs.push(format!("briefs.yaml/{m}: `{}` is placed none/v2 on `{m}`", t.id));
                }
                if t.when.trim().is_empty() {
                    errs.push(format!("briefs.yaml/{m}/{}: empty `when`", t.id));
                }
            }
        }
        for w in backtick_words(&b.built_in) {
            if !vocab.has_part(w) && !vocab.has_generator(w) && !vocab.has_harness(w) {
                errs.push(format!("briefs.yaml/{m}: built_in word `{w}` not in vocab.yaml"));
            }
        }
        if b.search.trim().is_empty() {
            errs.push(format!("briefs.yaml/{m}: empty search example"));
        }
    }
    Ok(errs)
}

fn render_brief(module: &str, b: &Brief, total: usize) -> Vec<String> {
    let mut lines = vec![format!("# card: {module}"), String::new(), b.summary.trim().to_string(), String::new(), "## Design decisions".into()];
    for d in &b.decisions {
        lines.push(String::new());
        lines.push(match &d.basic {
            Some(bk) => format!("### {} ({bk})", d.topic.trim()),
            None => format!("### {}", d.topic.trim()),
        });
        lines.push(d.rule.trim().to_string());
        for t in &d.techniques {
            lines.push(format!("- `{}` — Use when {}", t.id, t.when.trim()));
        }
    }
    lines.push(String::new());
    lines.push("## Built in".into());
    lines.push(b.built_in.trim().to_string());
    lines.push(String::new());
    lines.push("## More".into());
    lines.push(format!("`tfa onto search \"{}\"` for everything else; `tfa card {module} --all` for all {total} ids.", b.search.trim()));
    lines
}

const CAT: &[(&str, &[&str])] = &[
    ("diagnose", &["verify"]), ("measurement", &["verify"]), ("verification", &["verify"]),
    ("kernel-structure", &["sim", "obs", "policy"]), ("memory-layout", &["sim", "obs", "policy"]),
    ("registers-occupancy", &["sim", "obs", "policy"]), ("divergence", &["sim", "obs"]),
    ("vectorization", &["sim", "obs", "policy"]), ("simd-intrinsics", &["sim", "obs", "datapath"]),
    ("cache-blocking", &["sim", "policy"]), ("kernel-fusion", &["sim", "obs", "policy"]),
    ("codegen", &["sim", "obs", "policy"]), ("jit-compilation", &["sim", "policy", "runner"]),
    ("autotuning", &["sim", "policy", "verify"]), ("gpu-residency", &["sim", "obs", "runner"]),
    ("precision", &["sim", "policy", "verify"]), ("tensor-cores", &["policy"]),
    ("low-precision-training", &["policy", "algo"]), ("quantization", &["policy"]), ("sparsity", &["policy"]),
    ("attention-kernels", &["v2"]), ("kv-cache", &["v2"]), ("speculative-decoding", &["v2"]),
    ("memory-saving", &["policy", "algo"]),
    ("thread-sync-reduction", &["runner"]), ("launch-sync", &["runner"]), ("async-pipelining", &["runner", "datapath"]),
    ("communication-overlap", &["runner"]), ("multi-device", &["runner"]), ("parallelism-data", &["runner"]),
    ("parallelism-model", &["runner"]), ("cpu-parallel", &["runner", "sim"]), ("scheduling-batching", &["runner"]),
    ("data-pipeline", &["datapath"]), ("preprocessing-reduction", &["datapath", "obs"]),
    ("postprocessing-reduction", &["datapath"]),
    ("convergence-control", &["sim", "algo"]), ("optimizer-design", &["algo"]), ("training-loop", &["algo", "runner"]),
    ("hyperparameter-optimization", &["algo"]), ("warm-start-continuation", &["sim", "algo"]),
    ("algo-selection", &["sim", "algo"]), ("gradient-based", &["algo", "sim"]), ("gradient-free", &["algo"]),
    ("surrogate-optimization", &["algo", "sim"]), ("multi-objective", &["algo"]),
    ("problem-structure", &["sim"]), ("model-reduction", &["sim"]), ("linear-algebra", &["sim", "policy"]),
    ("integrator-solver", &["sim"]), ("contact-collision", &["sim"]), ("sim-porting", &["sim"]),
    ("env-vectorization", &["sim", "obs", "runner"]), ("differentiation", &["sim", "algo"]),
];
const CAT_DEFAULT: &[&str] = &["sim", "runner"];

const KW: &[(&str, &str)] = &[
    ("obs", r"reward|observ|terminat|auto-?reset|\breset|episode"),
    ("sim", r"physics|contact|collision|integrat|rigid|solver|aero|dynamics|substep"),
    ("policy", r"\bmlp|gemm|matmul|\bweights?\b|neural|(policy|value|q|actor|critic|target|dueling)[ -]?net|\bactor|\bcritics?\b|cublas|cutlass"),
    ("algo", r"optimi[sz]er|adam|learning.rate|\blr\b|\bgae\b|\bppo\b|advantage|\bloss(es)?\b|grad(ient)?.clip|replay|sample.effic"),
    ("runner", r"cuda.?graph|stream|\bevent|overlap|async|\bsync|nccl|all-?reduce|multi-gpu|\block(s|ed|ing|-free|free|step)?\b|mutex"),
    ("datapath", r"logg|checkpoint|\beval(s|uator)?\b|evaluation (loop|episode|run|interval|step)|dataloader|data.load|\bdisk|\bfile|serializ"),
    ("verify", r"benchmark|profil|\btest|determinis|nsight|regression|\bnan\b|measure"),
];
const V2_STRONG: &str = r"\bkv\b|kv-|attention|\battn|token|\bmoe\b|mixture.of.expert|speculative|decod|prefill|\blora|transformer|\bllm|prompt|vocab|\brope\b|paged|beam.search|serving|inference.server";
const V2_CATS: &[&str] = &["attention-kernels", "kv-cache", "speculative-decoding"];
const LLM_DOMAINS: &[&str] = &["llm-training", "llm-inference", "llm-finetuning"];
const NONE: &[(&str, &str)] = &[
    ("formal-verification-cdc", "FPGA RTL clock-domain-crossing formal proof; no software training path"),
    ("iterative-butterfly-twiddle-rom", "FPGA FFT hardware ROM/shift design; not a CPU/GPU training technique"),
    ("immediate-mesh-batching", "UI text glyph draw-call batching for rendering; no training-loop effect"),
    ("recoverable-hot-reload-loop", "interactive visualization hot-reload dev loop; not a training speed lever"),
];
const WEAKEN: &[&str] = &[
    "computed-codebook-decode", "learned-cost-model-beam-search", "measured-beam-search-early-stop",
    "speculative-parallel-eval-cancel", "encode-once-decode-many", "batched-paged-ingestion",
    "expiring-token-cache", "paged-optimizer-unified-memory",
];

fn py_split(s: &str) -> Vec<&str> {
    s.split(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)).filter(|w| !w.is_empty()).collect()
}

fn truthy(v: Option<&Y>) -> bool {
    match v {
        None | Some(Y::Null) => false,
        Some(Y::Bool(b)) => *b,
        Some(Y::Number(n)) => n.as_f64().map_or(true, |x| x != 0.0),
        Some(Y::String(s)) => !s.is_empty(),
        Some(Y::Sequence(s)) => !s.is_empty(),
        Some(Y::Mapping(m)) => !m.is_empty(),
        Some(Y::Tagged(_)) => true,
    }
}

fn ystr(v: Option<&Y>) -> String {
    match v {
        Some(Y::String(s)) => s.clone(),
        _ => String::new(),
    }
}

fn py_json_str(s: &str) -> String {
    serde_json::to_string(s).unwrap()
}

struct Info {
    cat: String,
    n: usize,
    claim: bool,
    ev: String,
    how: String,
}

pub fn primary<'a>(id: &str, cat: &str, mods: &[&'a str], brief_owner: &BTreeMap<&str, Vec<&str>>, placed: &BTreeSet<(String, String)>) -> &'a str {
    let v1: Vec<&'a str> = mods.iter().copied().filter(|m| MODULES.contains(m)).collect();
    if v1.is_empty() {
        return mods.iter().copied().find(|m| *m == "v2").or(mods.first().copied()).unwrap_or("none");
    }
    let owners = brief_owner.get(id).map(|v| v.as_slice()).unwrap_or(&[]);
    v1.iter().copied().find(|m| owners.contains(m))
        .or_else(|| v1.iter().copied().find(|m| placed.contains(&(m.to_string(), id.to_string()))))
        .or_else(|| CAT.iter().find(|(c, _)| *c == cat).and_then(|(_, pref)| pref.iter().find_map(|p| v1.iter().copied().find(|m| m == p))))
        .unwrap_or(v1[0])
}

pub fn card_line_id(l: &str) -> Option<&str> {
    let rest = l.strip_prefix("- [ ] ").or_else(|| l.strip_prefix("- "))?;
    let id = rest.split_whitespace().next()?;
    (!id.is_empty() && id.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-') && rest[id.len()..].starts_with(" — ")).then_some(id)
}

pub fn build(root: &Path) -> Result<Outcome, String> {
    build_opts(root, false)
}

fn load_map(p: &Path) -> BTreeMap<String, (Vec<String>, String)> {
    let Some(v) = std::fs::read_to_string(p).ok().and_then(|t| serde_yaml::from_str::<Y>(&t).ok()) else { return BTreeMap::new() };
    v.as_mapping()
        .map(|m| {
            m.iter()
                .filter_map(|(k, e)| {
                    let mods: Vec<String> = e.get("modules")?.as_sequence()?.iter().filter_map(|x| x.as_str().map(String::from)).collect();
                    Some((k.as_str()?.to_string(), (mods, ystr(e.get("reason_if_v2_or_none")))))
                })
                .collect()
        })
        .unwrap_or_default()
}

pub fn build_opts(root: &Path, rebuild_all: bool) -> Result<Outcome, String> {
    let o = root.join("ontology");
    let out = o.join("cards");
    let briefs = load_briefs(root)?;
    let prev = if rebuild_all { BTreeMap::new() } else { load_map(&out.join("card_map.yaml")) };
    let idx_v: J = serde_json::from_str(&std::fs::read_to_string(o.join("index.json")).map_err(|e| format!("index.json: {e}"))?).map_err(|e| format!("index.json: {e}"))?;
    let empty = serde_json::Map::new();
    let idx = idx_v["techniques"].as_object().unwrap_or(&empty);
    let tmd = std::fs::read_to_string(o.join("TECHNIQUES.md")).map_err(|e| format!("TECHNIQUES.md: {e}"))?;
    let row = Regex::new(r"(?m)^\| ([a-z0-9][^ |]*) \| ([^|]*?) \| ([^|]*?) \|").unwrap();
    let mut trows: BTreeMap<String, (String, String)> = BTreeMap::new();
    for c in row.captures_iter(&tmd) {
        if &c[1] != "id" {
            trows.insert(c[1].to_string(), (c[2].to_string(), c[3].to_string()));
        }
    }
    let mut files: Vec<_> = std::fs::read_dir(o.join("repos")).map_err(|e| format!("repos/: {e}"))?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "yaml")).collect();
    files.sort();
    let mut uses: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    let mut rdom: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut rclaim: BTreeMap<String, bool> = BTreeMap::new();
    for f in &files {
        let s = std::fs::read_to_string(f).map_err(|e| format!("{}: {e}", f.display()))?;
        let r: Y = serde_yaml::from_str(&s).map_err(|e| format!("{}: {e}", f.display()))?;
        let rn = match r.get("repo") {
            Some(Y::String(s)) => s.clone(),
            _ => f.file_name().unwrap().to_string_lossy().to_string(),
        };
        let doms = r.get("domains").and_then(|d| d.as_sequence()).map(|s| s.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
        rdom.insert(rn.clone(), doms);
        rclaim.insert(rn.clone(), truthy(r.get("speed_claims")));
        for t in r.get("techniques").and_then(|t| t.as_sequence()).map(|s| s.as_slice()).unwrap_or(&[]) {
            if let Some(Y::String(id)) = t.get("id") {
                if !id.is_empty() {
                    uses.entry(id.clone()).or_default().push((rn.clone(), ystr(t.get("training_use"))));
                }
            }
        }
    }
    let mut brief_owner: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for m in MODULES {
        if let Some(b) = briefs.get(*m) {
            for d in &b.decisions {
                for t in &d.techniques {
                    brief_owner.entry(t.id.as_str()).or_default().push(m);
                }
            }
        }
    }
    let mut placed: BTreeSet<(String, String)> = BTreeSet::new();
    for m in MODULES {
        for p in load_placement(&out.join(format!("placement/{m}.yaml"))).unwrap_or_default() {
            if !matches!(p.place, Place::None | Place::V2) {
                placed.insert((m.to_string(), p.id));
            }
        }
    }
    let ids: Vec<String> = trows.keys().chain(idx.keys()).cloned().collect::<BTreeSet<_>>().into_iter().collect();
    let kw: Vec<(&str, Regex)> = KW.iter().map(|(m, p)| (*m, Regex::new(p).unwrap())).collect();
    let v2 = Regex::new(V2_STRONG).unwrap();
    let no_uses = vec![];
    let mut cmap: BTreeMap<&str, (Vec<&str>, String)> = BTreeMap::new();
    let mut info: BTreeMap<&str, Info> = BTreeMap::new();
    for i in &ids {
        let e = idx.get(i);
        let tr = trows.get(i);
        let estr = |k: &str| e.and_then(|e| e[k].as_str()).filter(|s| !s.is_empty()).map(String::from);
        let cat = estr("category").unwrap_or_else(|| tr.map(|t| t.0.trim().to_string()).unwrap_or_default());
        let name = estr("name").unwrap_or_else(|| tr.map(|t| t.1.trim().to_string()).unwrap_or_default());
        let u = uses.get(i).unwrap_or(&no_uses);
        let repos: Vec<String> = match e.and_then(|e| e["repos"].as_array()).filter(|a| !a.is_empty()) {
            Some(a) => a.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect(),
            None => u.iter().map(|x| x.0.clone()).collect(),
        };
        let tu = u.iter().map(|x| x.1.as_str()).find(|s| !s.is_empty()).unwrap_or("");
        let text = [i.replace('-', " ").as_str(), i, &name, tu].join(" ").to_lowercase();
        let doms: BTreeSet<&str> = repos.iter().flat_map(|r| rdom.get(r).into_iter().flatten().map(|s| s.as_str())).collect();
        let mut mods: Vec<&str>;
        let reason: String;
        if let Some((pm, pr)) = prev.get(i.as_str()) {
            mods = pm.iter().filter_map(|m| buckets().find(|b| b == m)).collect();
            reason = pr.clone();
        } else if let Some((_, why)) = NONE.iter().find(|(n, _)| n == i) {
            mods = vec!["none"];
            reason = why.to_string();
        } else {
            mods = CAT.iter().find(|(c, _)| *c == cat).map(|(_, m)| *m).unwrap_or(CAT_DEFAULT).to_vec();
            let weaken = WEAKEN.contains(&i.as_str());
            let strong = !weaken && (V2_CATS.contains(&cat.as_str()) || v2.is_match(&i.replace('-', " ")));
            let weak = weaken || v2.is_match(&name.to_lowercase());
            for (m, re) in &kw {
                if re.is_match(&text) && !mods.contains(m) {
                    mods.push(m);
                }
            }
            if strong {
                mods = vec!["v2"];
                reason = "LLM-specific (attention/KV/token/MoE/decoding/serving)".into();
            } else if weak {
                mods.push("v2");
                reason = "described in LLM terms; mechanism kept in v1 modules too".into();
            } else if !doms.is_empty() && doms.iter().all(|d| LLM_DOMAINS.contains(d)) {
                mods.push("v2");
                reason = "evidence only from LLM repos; kept in v1 modules too".into();
            } else {
                reason = String::new();
            }
        }
        let mods: Vec<&str> = buckets().filter(|b| mods.contains(b)).collect();
        let mods = vec![primary(i, &cat, &mods, &brief_owner, &placed)];
        cmap.insert(i, (mods, reason));
        let claim = repos.iter().any(|r| rclaim.get(r).copied().unwrap_or(false));
        let ev = repos.iter().find(|r| rclaim.get(*r).copied().unwrap_or(false)).or(repos.first()).cloned().unwrap_or_else(|| "TECHNIQUES.md seed".into());
        let how_src = if tu.is_empty() { name.as_str() } else { tu };
        let w = py_split(how_src);
        let how = w.iter().take(20).copied().collect::<Vec<_>>().join(" ") + if w.len() > 20 { " …" } else { "" };
        info.insert(i, Info { cat: if cat.is_empty() { "uncategorized".into() } else { cat }, n: repos.len(), claim, ev, how: how.replace('\n', " ") });
    }
    let known: BTreeSet<String> = ids.iter().cloned().collect();
    let cmap_owned: BTreeMap<String, Vec<String>> = cmap.iter().map(|(k, (m, _))| ((*k).to_string(), m.iter().map(|x| (*x).to_string()).collect())).collect();
    let berrs = validate_briefs(root, &known, &cmap_owned)?;
    if !berrs.is_empty() {
        return Err(format!("briefs validation failed:\n  {}", berrs.join("\n  ")));
    }
    let mut cm = String::new();
    for i in &ids {
        let (m, r) = &cmap[i.as_str()];
        cm += &format!("{i}:\n  modules: [{}]\n", m.join(", "));
        if !r.is_empty() {
            cm += &format!("  reason_if_v2_or_none: {}\n", py_json_str(r));
        }
    }
    std::fs::write(out.join("card_map.yaml"), cm).map_err(|e| e.to_string())?;
    let mut counts = serde_json::Map::new();
    for b in buckets() {
        let mem: Vec<&str> = ids.iter().map(|s| s.as_str()).filter(|i| cmap[i].0.contains(&b)).collect();
        counts.insert(b.to_string(), json!(mem.len()));
        let mut groups: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for i in &mem {
            groups.entry(info[i].cat.as_str()).or_default().push(i);
        }
        let mut lines = if let Some(brief) = briefs.get(b) {
            let mut v = render_brief(b, brief, mem.len());
            v.push(String::new());
            v.push(format!("## Reference ({} techniques)", mem.len()));
            v
        } else {
            vec![format!("# card: {b} ({} techniques)", mem.len())]
        };
        let cat_h = if briefs.contains_key(b) { "###" } else { "##" };
        let mut gs: Vec<(&str, Vec<&str>)> = groups.into_iter().collect();
        gs.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(b.0)));
        for (g, mut items) in gs {
            lines.push(String::new());
            lines.push(format!("{cat_h} {g} ({})", items.len()));
            items.sort_by(|a, b| {
                let (x, y) = (&info[a], &info[b]);
                y.n.cmp(&x.n).then((!x.claim).cmp(&!y.claim)).then(a.cmp(b))
            });
            for i in items {
                let d = &info[i];
                let extra = if b == "none" { format!(" [{}]", cmap[i].1) } else { String::new() };
                lines.push(format!("- {i} — {} (repos: {}, evidence: {}){extra}", d.how, d.n, d.ev));
            }
        }
        lines.push(String::new());
        std::fs::write(out.join(format!("{b}.md")), lines.join("\n")).map_err(|e| e.to_string())?;
    }
    let multi = ids.iter().filter(|i| cmap[i.as_str()].0.iter().filter(|m| MODULES.contains(m)).count() > 1).count();
    let only_md: Vec<&String> = trows.keys().filter(|k| !idx.contains_key(*k)).collect();
    let only_idx: Vec<&String> = idx.keys().filter(|k| !trows.contains_key(*k)).collect();
    let data = json!({"ids": ids.len(), "techniques_md": trows.len(), "index": idx.len(), "only_in_md": only_md, "only_in_index": only_idx, "counts": counts, "multi_module": multi});
    let mut text = format!("card build: {} ids (TECHNIQUES.md {}, index.json {}), multi-module {multi} -> {}\n", ids.len(), trows.len(), idx.len(), out.display());
    for b in buckets() {
        text += &format!("  {b:<9}{}\n", counts[b]);
    }
    text += "next: tfa card coverage";
    Ok(Outcome::info(data, text))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn python_compat_helpers() {
        assert_eq!(py_split(" a\u{1f}b  c\n"), vec!["a", "b", "c"]);
        assert_eq!(py_json_str("a\"b\\c\nd—é"), "\"a\\\"b\\\\c\\nd—é\"");
        assert!(truthy(Some(&serde_yaml::from_str::<Y>("[1]").unwrap())));
        assert!(!truthy(Some(&serde_yaml::from_str::<Y>("[]").unwrap())));
        assert_eq!(card_line_id("- soa-layout — x (repos: 1, evidence: a/b)"), Some("soa-layout"));
        assert_eq!(card_line_id("- [ ] soa-layout — x"), Some("soa-layout"));
        assert_eq!(card_line_id("- `soa-layout` — Use when x"), None);
        assert_eq!(card_line_id("- B1 Memory"), None);
        let bo: BTreeMap<&str, Vec<&str>> = [("a", vec!["algo"])].into_iter().collect();
        let pl: BTreeSet<(String, String)> = [("obs".to_string(), "b".to_string())].into_iter().collect();
        assert_eq!(primary("a", "", &["sim", "algo"], &bo, &pl), "algo");
        assert_eq!(primary("b", "", &["sim", "obs", "v2"], &bo, &pl), "obs");
        assert_eq!(primary("c", "", &["policy", "v2"], &bo, &pl), "policy");
        assert_eq!(primary("d", "", &["v2"], &bo, &pl), "v2");
        assert_eq!(primary("e", "", &["none"], &bo, &pl), "none");
        assert_eq!(primary("f", "cpu-parallel", &["sim", "runner"], &bo, &pl), "runner");
        assert_eq!(primary("g", "unknown-cat", &["sim", "runner"], &bo, &pl), "sim");
    }
}
