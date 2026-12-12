use serde::Deserialize;
use serde_yaml::Value;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize, Default, Clone)]
#[serde(default)]
pub struct RepoRec {
    pub repo: String,
    pub url: Option<String>,
    /// `repo` (default: a git repository pinned at `commit`) | `doc` (paper/blog/manual: no commit,
    /// evidence paths are URLs, `url` is the main document)
    pub source_kind: Option<String>,
    pub commit: Option<String>,
    pub analyzed: Option<Value>,
    pub domains: Vec<String>,
    pub relevance: Option<String>,
    pub summary: Option<String>,
    pub speed_claims: Vec<Claim>,
    pub techniques: Vec<Tech>,
    pub verification: Vec<Verif>,
    pub benchmark_method: Vec<Value>,
    pub anti_patterns: Vec<Anti>,
    pub notes: Vec<Value>,
}

#[derive(Debug, Deserialize, Default, Clone)]
#[serde(default)]
pub struct Claim {
    pub quote: Option<String>,
    pub source: Option<String>,
    pub hardware: Option<Value>,
    pub precision: Option<String>,
    pub scale: Option<Value>,
    pub step_definition: Option<Value>,
    pub value: Option<Value>,
    pub unit: Option<Value>,
    pub normalized: Option<Value>,
    pub caveats: Vec<Value>,
}

#[derive(Debug, Deserialize, Default, Clone)]
#[serde(default)]
pub struct Tech {
    pub id: String,
    pub new: Option<bool>,
    pub name: Option<String>,
    pub category: Option<String>,
    pub bottlenecks: Vec<String>,
    pub evidence: Vec<Evidence>,
    pub excerpt: Option<String>,
    pub effect: Option<Value>,
    pub pitfalls: Vec<Value>,
    pub training_use: Option<String>,
}

#[derive(Debug, Deserialize, Default, Clone)]
#[serde(default)]
pub struct Evidence {
    pub path: Option<String>,
    pub symbol: Option<Value>,
    pub lines: Option<Value>,
}

#[derive(Debug, Deserialize, Default, Clone)]
#[serde(default)]
pub struct Verif {
    pub kind: Option<String>,
    pub path: Option<Value>,
    pub desc: Option<String>,
}

#[derive(Debug, Deserialize, Default, Clone)]
#[serde(default)]
pub struct Anti {
    pub desc: Option<String>,
    pub evidence: Option<Value>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
pub struct Vocab {
    pub relevance: Vec<String>,
    pub precision: Vec<String>,
    pub verification_kinds: Vec<String>,
    pub domains: Vec<String>,
    pub categories: Vec<String>,
    pub bottlenecks: Vec<String>,
}

/// Render any YAML value as a short single-line string.
pub fn vs(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        other => serde_yaml::to_string(other)
            .unwrap_or_default()
            .trim()
            .replace('\n', "; "),
    }
}

pub fn ovs(v: &Option<Value>) -> String {
    v.as_ref().map(vs).unwrap_or_default()
}

pub struct Loaded {
    pub file: PathBuf,
    pub rec: Result<RepoRec, String>,
}

pub fn root_from(arg: &Option<PathBuf>) -> PathBuf {
    if let Some(p) = arg {
        return p.clone();
    }
    // walk up from cwd until ontology/vocab.yaml is found
    let mut d = std::env::current_dir().expect("cwd");
    loop {
        if d.join("ontology").join("vocab.yaml").exists() {
            return d;
        }
        if !d.pop() {
            eprintln!("ontology/vocab.yaml not found; pass --root");
            std::process::exit(2);
        }
    }
}

pub fn load_vocab(root: &Path) -> Vocab {
    let p = root.join("ontology").join("vocab.yaml");
    let s = fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    serde_yaml::from_str(&s).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

pub fn load_records(root: &Path) -> Vec<Loaded> {
    let dir = root.join("ontology").join("repos");
    let mut files: Vec<PathBuf> = fs::read_dir(&dir)
        .map(|it| {
            it.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().map(|x| x == "yaml" || x == "yml").unwrap_or(false))
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    files
        .into_iter()
        .map(|file| {
            let rec = fs::read_to_string(&file)
                .map_err(|e| e.to_string())
                .and_then(|s| serde_yaml::from_str::<RepoRec>(&s).map_err(|e| e.to_string()));
            Loaded { file, rec }
        })
        .collect()
}

/// Technique ids declared in ontology/TECHNIQUES.md (first column of the table).
pub fn known_ids(root: &Path) -> BTreeSet<String> {
    let s = fs::read_to_string(root.join("ontology").join("TECHNIQUES.md")).unwrap_or_default();
    s.lines()
        .filter_map(|l| {
            let l = l.trim();
            if !l.starts_with('|') {
                return None;
            }
            let id = l.trim_matches('|').split('|').next()?.trim().to_string();
            if id.is_empty() || id == "id" || id.starts_with("---") {
                None
            } else {
                Some(id)
            }
        })
        .collect()
}

pub fn file_key(repo: &str) -> String {
    repo.replace('/', "__")
}

/// Link for one evidence path. A path that already is a URL (document evidence) is returned as is,
/// never glued under `github.com/<repo>/blob/<commit>/`.
pub fn blob_url(repo: &str, commit: &Option<String>, path: &str) -> String {
    if is_url(path) {
        return path.trim().to_string();
    }
    let r = commit.as_deref().filter(|c| !c.is_empty()).unwrap_or("HEAD");
    format!("https://github.com/{repo}/blob/{r}/{}", path.trim_start_matches('/'))
}

pub fn is_url(p: &str) -> bool {
    let p = p.trim();
    p.starts_with("http://") || p.starts_with("https://")
}

impl RepoRec {
    /// Document source (paper, blog, manual): no commit, URL evidence.
    pub fn is_doc(&self) -> bool {
        self.source_kind.as_deref() == Some("doc")
    }
}

/// `analyses/<key>.md`, or for a document source split into several analyses the first
/// `analyses/<key>-*.md` (sorted). Relative to the plugin root.
pub fn analysis_rel(root: &Path, key: &str) -> Option<String> {
    if root.join("analyses").join(format!("{key}.md")).exists() {
        return Some(format!("analyses/{key}.md"));
    }
    let mut v: Vec<String> = fs::read_dir(root.join("analyses"))
        .ok()?
        .flatten()
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.starts_with(&format!("{key}-")) && n.ends_with(".md"))
        .collect();
    v.sort();
    v.into_iter().next().map(|n| format!("analyses/{n}"))
}

/// Canonical technique rows of ontology/TECHNIQUES.md: id -> (category, one-line name).
/// The single source of truth for a technique's title and category.
pub fn canonical(root: &Path) -> std::collections::BTreeMap<String, (String, String)> {
    let s = fs::read_to_string(root.join("ontology").join("TECHNIQUES.md")).unwrap_or_default();
    s.lines()
        .filter_map(|l| {
            let l = l.trim();
            let c: Vec<&str> = l.strip_prefix('|')?.strip_suffix('|')?.split(" | ").map(str::trim).collect();
            if c.len() < 3 || c[0].is_empty() || c[0] == "id" || c[0].starts_with("---") {
                return None;
            }
            Some((c[0].to_string(), (c[1].to_string(), c[2..].join(" | "))))
        })
        .collect()
}

pub fn is_kebab(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('-')
        && !s.ends_with('-')
        && s.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

#[derive(serde::Deserialize, Default)]
pub struct Pillars {
    #[serde(default)]
    pub pillars: Vec<Pillar>,
}

#[derive(serde::Deserialize, Default)]
pub struct Pillar {
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub intro: String,
    #[serde(default)]
    pub sections: Vec<PillarSection>,
}

#[derive(serde::Deserialize, Default)]
pub struct PillarSection {
    pub title: String,
    #[serde(default)]
    pub categories: Vec<String>,
    #[serde(default)]
    pub bottlenecks: Vec<String>,
}
