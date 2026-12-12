//! `tfa onto update`: add or refresh ontology sources in one step that cannot leave the ontology
//! inconsistent.
//!
//! ```text
//! tfa onto update <url|owner/name>[@sha] ...   fetch at a pinned commit, write a work packet per repo
//! tfa onto update --refresh <owner/name|all>   re-pin an existing record to the repo's HEAD (packet if it moved)
//! tfa onto update                              resume: apply every packet whose output is ready
//! ```
//!
//! The analysis and technique extraction are LLM work: the command never calls a model. It writes
//! `work/onto-update/<key>/PACKET.md` for an agent, which leaves its answer in `<key>/out/`
//! (`<key>.yaml` record, `<key>.md` analysis, `catalog.yaml` rows for new technique ids,
//! optionally `placement.yaml`). Re-running the command picks the answers up and runs, as one
//! transaction over a snapshot of `ontology/`:
//!
//! 1. evidence check against the pinned checkout: every path exists at the commit, every
//!    identifier-like symbol occurs in its file, excerpts are found (warning); old ids
//!    (ALIASES.md) rewritten; new ids need a catalog row; near-duplicates of existing techniques
//!    (dense cosine >= 0.88) are refused unless the row says why they differ (`similar_ok`)
//! 2. apply: record + analysis + catalog rows (TECHNIQUES.md)
//! 3. `tfa validate --strict` · `tfa build` · `tfa card build` (sticky) · placements
//!    (`out/placement.yaml`, then `tfa onto place`) — ids still unplaced -> PLACE.md packet
//! 4. `tfa card coverage` + `--placement` · `tfa onto index` (incremental, GPU under .gpu-lock)
//! 5. `tfa onto eval`: recall@1 and recall@5 (all and technique scope) must not drop
//!
//! Any failure restores the snapshot (ontology/, generated docs, written analyses) and keeps the
//! packet for another try; success marks the job done and logs it to work/onto-update/LOG.md.
use crate::model::{self, file_key, is_url, RepoRec};
use crate::unit::Outcome;
use crate::util::Res;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

pub const STATE_REL: &str = "work/onto-update";
pub const CACHE_REL: &str = "work/onto-cache";
const DUP_COS: f32 = 0.88;
const GENERATED_DOCS: &[&str] = &["CATALOG.md", "BOTTLENECKS.md", "PILLARS.md", "SPEED_CLAIMS.md", "ANTI_PATTERNS.md", "COVERAGE.md"];

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Job {
    pub repo: String,
    pub url: String,
    pub commit: String,
    /// add | refresh
    pub kind: String,
    /// refresh: the commit the record had
    #[serde(default)]
    pub old_commit: Option<String>,
    /// packet | place | done
    pub phase: String,
    pub checkout: String,
    #[serde(default)]
    pub applied: Option<String>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct CatalogRow {
    pub id: String,
    pub category: String,
    pub name: String,
    /// why this is not the near-duplicate the dedupe gate found
    #[serde(default)]
    pub similar_ok: Option<String>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct PlaceRow {
    pub module: String,
    pub id: String,
    pub place: String,
    #[serde(default)]
    pub note: Option<String>,
}

pub struct Opts {
    pub sources: Vec<String>,
    pub refresh: Vec<String>,
    pub queries: Option<PathBuf>,
    pub skip_eval: bool,
}

fn git(dir: Option<&Path>, args: &[&str]) -> Res<String> {
    let mut c = Command::new("git");
    if let Some(d) = dir {
        c.arg("-C").arg(d);
    }
    let o = c.args(args).output().map_err(|e| format!("git: {e}"))?;
    if !o.status.success() {
        return Err(format!("git {}: {}", args.join(" "), String::from_utf8_lossy(&o.stderr).trim()));
    }
    Ok(String::from_utf8_lossy(&o.stdout).trim().to_string())
}

fn is_sha(s: &str) -> bool {
    s.len() == 40 && s.chars().all(|c| c.is_ascii_hexdigit()) && !s.chars().all(|c| c == '0')
}

/// `https://github.com/o/r(.git)(@sha)` | `o/r(@sha)` -> (owner/name, clone url, pinned sha?)
pub fn parse_source(s: &str) -> Res<(String, String, Option<String>)> {
    let s = s.trim().trim_end_matches('/');
    let (body, pin) = match s.rsplit_once('@') {
        Some((b, p)) if is_sha(p) => (b, Some(p.to_lowercase())),
        Some((_, p)) => return Err(format!("{s}: `@{p}` is not a 40-hex commit")),
        None => (s, None),
    };
    let rest = body.trim_end_matches(".git");
    let repo = if let Some(r) = rest.strip_prefix("https://github.com/").or_else(|| rest.strip_prefix("http://github.com/")) {
        r.to_string()
    } else if !rest.contains("://") && rest.matches('/').count() == 1 {
        rest.to_string()
    } else {
        return Err(format!("{s}: expected https://github.com/<owner>/<name>[@sha] or <owner>/<name>[@sha] (documents: write a `source_kind: doc` record by hand)"));
    };
    if repo.split('/').any(|p| p.is_empty()) || repo.starts_with("ref/") {
        return Err(format!("{s}: not a repository"));
    }
    Ok((repo.clone(), format!("https://github.com/{repo}.git"), pin))
}

/// Fetch `sha` (default: remote HEAD) shallowly into the cache checkout; returns (sha, checkout dir).
pub fn fetch(root: &Path, repo: &str, url: &str, pin: Option<&str>, also: Option<&str>) -> Res<(String, PathBuf)> {
    let sha = match pin {
        Some(p) => p.to_string(),
        None => {
            let out = git(None, &["ls-remote", url, "HEAD"])?;
            out.split_whitespace().next().filter(|s| is_sha(s)).ok_or(format!("{url}: no HEAD"))?.to_string()
        }
    };
    let dir = root.join(CACHE_REL).join(file_key(repo));
    if !dir.join(".git").exists() {
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        git(Some(&dir), &["init", "-q"])?;
        git(Some(&dir), &["remote", "add", "origin", url])?;
    }
    git(Some(&dir), &["fetch", "-q", "--depth", "1", "origin", &sha])?;
    if let Some(o) = also {
        let _ = git(Some(&dir), &["fetch", "-q", "--depth", "1", "origin", o]);
    }
    git(Some(&dir), &["checkout", "-q", "--force", "--detach", &sha])?;
    let head = git(Some(&dir), &["rev-parse", "HEAD"])?;
    if head != sha {
        return Err(format!("{repo}: checked out {head}, wanted {sha}"));
    }
    Ok((sha, dir))
}

fn state(root: &Path) -> PathBuf {
    root.join(STATE_REL)
}
fn job_dir(root: &Path, key: &str) -> PathBuf {
    state(root).join(key)
}
fn load_job(d: &Path) -> Option<Job> {
    serde_json::from_str(&std::fs::read_to_string(d.join("job.json")).ok()?).ok()
}
fn save_job(d: &Path, j: &Job) -> Res {
    std::fs::create_dir_all(d.join("out")).map_err(|e| e.to_string())?;
    std::fs::write(d.join("job.json"), serde_json::to_string_pretty(j).unwrap()).map_err(|e| e.to_string())
}
fn today() -> String {
    // civil date from the system clock (UTC), no extra dependency
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    let z = secs / 86400 + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

// ---------------------------------------------------------------- packets

fn packet(root: &Path, j: &Job, key: &str) -> String {
    let d = job_dir(root, key);
    let out = d.join("out");
    let mut s = format!(
        "# ontology work packet: {} @ {}\n\n\
         The repository is checked out read-only at `{}` (commit `{}`). Read its source; do not run it.\n\
         Write your answer into `{}` and then run `tfa onto update` (no arguments) from the plugin root.\n\
         Nothing reaches the ontology unless every check below passes.\n\n",
        j.repo,
        &j.commit[..12],
        j.checkout,
        j.commit,
        out.display()
    );
    if j.kind == "refresh" {
        let old = j.old_commit.clone().unwrap_or_default();
        let rec = root.join("ontology/repos").join(format!("{key}.yaml"));
        s += &format!(
            "## Refresh\n\nThe record `{}` was written at `{old}`; the repository is now at `{}`. A re-pinned copy is `out/{key}.yaml.draft`: edit it, save as `out/{key}.yaml`\n\
             (`out/{key}.md` only if the analysis changes; the current one is kept otherwise).\n\
             Keep technique ids; fix evidence that moved, add techniques that are new since, drop ones that are gone.\n\n",
            rec.display(),
            j.commit
        );
        if let Ok(stat) = git(Some(Path::new(&j.checkout)), &["diff", "--stat=120", &old, &j.commit]) {
            let lines: Vec<&str> = stat.lines().collect();
            let tail = if lines.len() > 60 { format!("\n... ({} files)\n", lines.len()) } else { String::new() };
            s += &format!("Changed since `{}` (git diff --stat):\n\n```\n{}{tail}\n```\n\n", &old[..12.min(old.len())], lines.iter().take(60).copied().collect::<Vec<_>>().join("\n"));
        }
        if let Some(r) = std::fs::read_to_string(&rec).ok().and_then(|t| serde_yaml::from_str::<RepoRec>(&t).ok()) {
            let gone: Vec<String> = r
                .techniques
                .iter()
                .flat_map(|t| t.evidence.iter().filter_map(move |e| e.path.clone().map(|p| (t.id.clone(), p))))
                .filter(|(_, p)| !is_url(p) && git(Some(Path::new(&j.checkout)), &["cat-file", "-e", &format!("{}:{}", j.commit, p.trim_start_matches('/'))]).is_err())
                .map(|(t, p)| format!("- `{t}`: `{p}`"))
                .collect();
            if !gone.is_empty() {
                s += &format!("Evidence paths that no longer exist at the new commit:\n\n{}\n\n", gone.join("\n"));
            }
        }
    }
    s += &format!(
        "## Write\n\n\
         1. `out/{key}.yaml` — the repository record, schema `ontology/SCHEMA.md`, vocabulary `ontology/vocab.yaml`.\n   \
            `repo: {}`, `url: https://github.com/{}`, `commit: {}` (exactly), `analyzed: {}`.\n   \
            relevance `none` is fine (summary + why in notes, `techniques: []`).\n\
         2. `out/{key}.md` — the human analysis (Korean, like the other files in `analyses/`): what the repo does, how it gets its speed, what applies to Rust+CUDA RL/sim training.\n\
         3. `out/catalog.yaml` — one row per technique id that is NOT already in `ontology/TECHNIQUES.md`:\n   \
            `- {{id: kebab-id, category: <vocab category>, name: \"<= 60 chars, names the mechanism, not this repo\"}}`\n\n\
         ## Rules (checked)\n\n\
         - Reuse ids. Before inventing one, run `tfa onto search --kind technique \"<the mechanism in a sentence>\"`; same mechanism -> same id, put the repo-specific detail in `name`/`excerpt`/`pitfalls`.\n  \
           A new id whose name is too close to an existing technique (cosine >= {DUP_COS}) is refused; if it really differs, add `similar_ok: \"<how>\"` to its catalog row.\n\
         - Old ids from `ontology/ALIASES.md` are rewritten to the canonical id automatically.\n\
         - Evidence: `path` relative to the repo root and present at `{}`; `symbol` must occur in that file; `excerpt` copied verbatim (<= 10 lines).\n  \
           Prefer source code; a README/docs path is allowed only when the code is not in the repo. No URLs in `path` (cite papers in `effect.source`).\n\
         - Measured effects only from the repo itself (`effect: {{claim, source, conditions}}`), else `effect: null`.\n",
        j.repo, j.repo, j.commit, today(), j.commit
    );
    s
}

fn place_packet(root: &Path, unplaced: &[String]) -> String {
    let mut s = String::from(
        "# ontology work packet: placements\n\n\
         `tfa card build` put these technique ids on module cards that have no placement for them yet.\n\
         Decide where each is applied in the native rebuild and write the rows to `out/placement.yaml` of the job that introduced the id\n\
         (any job's `out/placement.yaml` is read), then run `tfa onto update` again.\n\n\
         Row: `- {module: <card>, id: <id>, place: <word>, note: \"one line telling the worker what to do\"}`\n\n\
         Words (`ontology/cards/vocab.yaml`): `part:<p>` only if `native/fta-core/parts/<p>.yaml` embeds the id; `generator:<f>` only if the skeleton generator builds it;\n\
         `slot:<kind>` = the worker implements it in kernels of that kind (note required); `repair:<fta-prof rule>`; `harness:<tool>`; `v2` (LLM-only); `none` (no training-speed effect here; note why).\n\
         A slot kind's owner card (`slot_kinds[].module`) vetoes: if it places the id `none`, other cards may not put it on that kind.\n\
         Look at how similar techniques are placed: `ontology/cards/placement/<module>.yaml`.\n\n## Unplaced\n\n",
    );
    for u in unplaced {
        let (m, id) = u.split_once(": ").unwrap_or(("?", u));
        let line = std::fs::read_to_string(root.join(format!("ontology/cards/{m}.md"))).ok().and_then(|t| t.lines().find(|l| l.starts_with(&format!("- [ ] {id} "))).map(String::from)).unwrap_or_default();
        s += &format!("- {m} / `{id}` — {}\n", line.trim_start_matches("- [ ] "));
    }
    s
}

// ---------------------------------------------------------------- checks

/// Identifier-like symbols (no spaces, >= 3 chars) must occur in the file; returns the last part checked.
fn symbol_key(sym: &str) -> Option<String> {
    let s = sym.trim().trim_end_matches("()");
    if s.len() < 3 || s.chars().any(char::is_whitespace) || !s.chars().all(|c| c.is_ascii_alphanumeric() || "_:.#<>-/$@".contains(c)) {
        return None;
    }
    let last = s.rsplit(|c| c == ':' || c == '.' || c == '#' || c == '/').find(|p| !p.is_empty())?;
    let last = last.split('<').next().unwrap_or(last);
    (last.len() >= 3).then(|| last.to_string())
}

pub struct Staged {
    pub key: String,
    pub record: String,
    pub analysis: Option<String>,
    pub catalog: Vec<CatalogRow>,
    pub placement: Vec<PlaceRow>,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub rewrites: Vec<String>,
}

fn read_yaml_list<T: for<'de> Deserialize<'de>>(p: &Path) -> Res<Vec<T>> {
    match std::fs::read_to_string(p) {
        Ok(t) if t.trim().is_empty() => Ok(vec![]),
        Ok(t) => serde_yaml::from_str::<Vec<T>>(&t).map_err(|e| format!("{}: {e}", p.display())),
        Err(_) => Ok(vec![]),
    }
}

/// Check one job's answer against its checkout (nothing written).
pub fn stage(root: &Path, j: &Job, key: &str, searcher: Option<&crate::onto_search::Searcher>) -> Res<Option<Staged>> {
    let out = job_dir(root, key).join("out");
    let rp = out.join(format!("{key}.yaml"));
    let Ok(mut text) = std::fs::read_to_string(&rp) else { return Ok(None) };
    let mut st = Staged {
        key: key.into(),
        record: String::new(),
        analysis: std::fs::read_to_string(out.join(format!("{key}.md"))).ok(),
        catalog: read_yaml_list(&out.join("catalog.yaml"))?,
        placement: read_yaml_list(&out.join("placement.yaml"))?,
        errors: vec![],
        warnings: vec![],
        rewrites: vec![],
    };
    // old ids -> canonical
    let aliases = crate::validate::aliases(root);
    for (old, new) in &aliases {
        let re = regex::Regex::new(&format!(r"(?m)^(\s*-?\s*id:\s*['\x22]?){}(['\x22]?\s*)$", regex::escape(old))).unwrap();
        if re.is_match(&text) {
            text = re.replace_all(&text, format!("${{1}}{new}${{2}}")).to_string();
            st.rewrites.push(format!("{old} -> {new}"));
        }
    }
    // new ids are promoted into the catalog (TECHNIQUES.md) on apply, so they are no longer `new`
    let re_new = regex::Regex::new(r"(?m)^(\s*)new:\s*true\s*$").unwrap();
    text = re_new.replace_all(&text, "${1}new: false").to_string();
    st.record = text.clone();
    let r: RepoRec = match serde_yaml::from_str(&text) {
        Ok(r) => r,
        Err(e) => {
            st.errors.push(format!("{}: {e}", rp.display()));
            return Ok(Some(st));
        }
    };
    if r.repo != j.repo {
        st.errors.push(format!("repo `{}` != `{}`", r.repo, j.repo));
    }
    if r.commit.as_deref() != Some(j.commit.as_str()) {
        st.errors.push(format!("commit {:?} != pinned {}", r.commit, j.commit));
    }
    if r.is_doc() {
        st.errors.push("source_kind doc: documents are not fetched by `tfa onto update`".into());
    }
    if j.kind != "refresh" && st.analysis.as_deref().map(str::trim).unwrap_or("").is_empty() {
        st.errors.push(format!("out/{key}.md (analysis) missing or empty"));
    }
    let co = Path::new(&j.checkout);
    let canon = model::canonical(root);
    let vocab = model::load_vocab(root);
    let rows: BTreeMap<&str, &CatalogRow> = st.catalog.iter().map(|c| (c.id.as_str(), c)).collect();
    let mut files: BTreeMap<String, Option<String>> = BTreeMap::new();
    for t in &r.techniques {
        let tag = format!("{}", t.id);
        for e in &t.evidence {
            let Some(p) = e.path.as_deref().map(str::trim).filter(|p| !p.is_empty()) else { continue };
            if is_url(p) {
                st.errors.push(format!("{tag}: evidence path is a URL ({p}); cite documents in effect.source"));
                continue;
            }
            let p = p.trim_start_matches('/');
            let body = files.entry(p.to_string()).or_insert_with(|| git(Some(co), &["show", &format!("{}:{p}", j.commit)]).ok()).clone();
            let Some(body) = body else {
                st.errors.push(format!("{tag}: `{p}` does not exist at {}", &j.commit[..12]));
                continue;
            };
            if let Some(k) = e.symbol.as_ref().and_then(|v| v.as_str()).and_then(symbol_key) {
                if !body.contains(&k) {
                    st.errors.push(format!("{tag}: symbol `{k}` not found in `{p}`"));
                }
            }
        }
        if let Some(x) = t.excerpt.as_deref().filter(|x| !x.trim().is_empty()) {
            let norm = |s: &str| s.split_whitespace().collect::<String>();
            let all: String = files.values().flatten().map(|b| norm(b)).collect();
            let lines: Vec<String> = x.lines().map(norm).filter(|l| l.chars().count() >= 12 && !l.starts_with("...") && !l.starts_with("//...")).collect();
            if !lines.is_empty() && !lines.iter().any(|l| all.contains(l.as_str())) {
                st.warnings.push(format!("{tag}: excerpt not found verbatim in the cited files"));
            }
        }
        if !canon.contains_key(&t.id) {
            match rows.get(t.id.as_str()) {
                None => st.errors.push(format!("{tag}: new id needs a row in out/catalog.yaml (or reuse an existing id)")),
                Some(c) => {
                    if !vocab.categories.contains(&c.category) {
                        st.errors.push(format!("{tag}: catalog category `{}` not in ontology/vocab.yaml", c.category));
                    }
                    let n = c.name.trim();
                    if n.is_empty() || n.contains('\n') || n.contains('|') || n.chars().count() > 120 {
                        st.errors.push(format!("{tag}: catalog name must be one line, no `|`, <= 120 chars"));
                    }
                    if let (Some(s), true) = (searcher, c.similar_ok.as_deref().unwrap_or("").trim().is_empty()) {
                        if let Some((other, cos)) = nearest(s, &format!("{n}. {}", t.training_use.clone().unwrap_or_default())) {
                            if cos >= DUP_COS && other != t.id {
                                st.errors.push(format!("{tag}: near-duplicate of `{other}` (cosine {cos:.3}); reuse it, or add `similar_ok: \"<how it differs>\"`"));
                            }
                        }
                    }
                }
            }
        }
    }
    for c in &st.catalog {
        if canon.contains_key(&c.id) {
            st.warnings.push(format!("catalog row `{}` already in TECHNIQUES.md (ignored)", c.id));
        } else if !model::is_kebab(&c.id) {
            st.errors.push(format!("catalog id `{}` is not kebab-case", c.id));
        }
    }
    Ok(Some(st))
}

/// Nearest existing technique (technique-kind chunks) to `text`, by dense cosine.
fn nearest(s: &crate::onto_search::Searcher, text: &str) -> Option<(String, f32)> {
    let qv = s.embed_query(text)?;
    let r = s.rank(text, Some("technique"), crate::onto_search::Mode::Dense, Some(&qv));
    r.first().map(|(i, sc, _)| (s.cs[*i].tech.clone(), *sc))
}

// ---------------------------------------------------------------- transaction

fn snapshot(root: &Path, snap: &Path) -> Res {
    let _ = std::fs::remove_dir_all(snap);
    crate::native_new::copy_tree(&root.join("ontology"), &snap.join("ontology"))?;
    std::fs::create_dir_all(snap.join("docs")).map_err(|e| e.to_string())?;
    for d in GENERATED_DOCS {
        let p = root.join("docs").join(d);
        if p.exists() {
            std::fs::copy(&p, snap.join("docs").join(d)).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

fn restore(root: &Path, snap: &Path, written: &[(PathBuf, Option<Vec<u8>>)]) -> Res {
    let o = root.join("ontology");
    std::fs::remove_dir_all(&o).map_err(|e| format!("restore: {e}"))?;
    crate::native_new::copy_tree(&snap.join("ontology"), &o)?;
    for d in GENERATED_DOCS {
        let s = snap.join("docs").join(d);
        if s.exists() {
            std::fs::copy(&s, root.join("docs").join(d)).map_err(|e| e.to_string())?;
        }
    }
    for (p, old) in written {
        match old {
            Some(b) => std::fs::write(p, b).map_err(|e| e.to_string())?,
            None => {
                let _ = std::fs::remove_file(p);
            }
        }
    }
    let _ = std::fs::remove_dir_all(snap);
    Ok(())
}

/// recall@1 / recall@5 per (scope) of `tfa onto eval` (auto mode).
fn recalls(o: &Outcome) -> BTreeMap<String, (f64, f64)> {
    o.data["results"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|r| r["mode"] == "auto")
        .map(|r| (r["scope"].as_str().unwrap_or("").to_string(), (r["recall@1"].as_f64().unwrap_or(0.0), r["recall@5"].as_f64().unwrap_or(0.0))))
        .collect()
}

struct Lock(PathBuf);
impl Drop for Lock {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir(&self.0);
    }
}

pub fn run(root: &Path, o: &Opts) -> Res<Outcome> {
    std::fs::create_dir_all(state(root)).map_err(|e| e.to_string())?;
    let lock = state(root).join(".lock");
    std::fs::create_dir(&lock).map_err(|_| format!("{} exists: another `tfa onto update` is running (remove it if not)", lock.display()))?;
    let _lock = Lock(lock);
    let mut log: Vec<String> = Vec::new();
    // ---- new packets
    let mut made = Vec::new();
    let mut targets: Vec<(String, String, Option<String>, String, Option<String>)> = Vec::new(); // repo, url, pin, kind, old
    for s in &o.sources {
        let (repo, url, pin) = parse_source(s)?;
        let key = file_key(&repo);
        if root.join("ontology/repos").join(format!("{key}.yaml")).exists() {
            return Err(format!("{repo} already has a record; use --refresh {repo}"));
        }
        targets.push((repo, url, pin, "add".into(), None));
    }
    let recs: Vec<RepoRec> = model::load_records(root).into_iter().filter_map(|l| l.rec.ok()).collect();
    for r in &o.refresh {
        let pick: Vec<&RepoRec> = if r == "all" { recs.iter().filter(|x| !x.is_doc()).collect() } else { recs.iter().filter(|x| &x.repo == r).collect() };
        if pick.is_empty() {
            return Err(format!("--refresh {r}: no such record"));
        }
        for x in pick {
            if x.is_doc() {
                return Err(format!("--refresh {}: a document source has no commit to refresh", x.repo));
            }
            targets.push((x.repo.clone(), format!("https://github.com/{}.git", x.repo), None, "refresh".into(), x.commit.clone()));
        }
    }
    for (repo, url, pin, kind, old) in targets {
        let key = file_key(&repo);
        let d = job_dir(root, &key);
        if load_job(&d).map(|j| j.phase != "done").unwrap_or(false) {
            log.push(format!("{repo}: a packet is already open ({}), skipped", d.join("PACKET.md").display()));
            continue;
        }
        let (sha, co) = match fetch(root, &repo, &url, pin.as_deref(), old.as_deref()) {
            Ok(x) => x,
            Err(e) => {
                log.push(format!("{repo}: fetch failed: {e}"));
                continue;
            }
        };
        if kind == "refresh" && old.as_deref() == Some(sha.as_str()) {
            log.push(format!("{repo}: up to date at {}", &sha[..12]));
            continue;
        }
        let j = Job { repo: repo.clone(), url, commit: sha.clone(), kind, old_commit: old, phase: "packet".into(), checkout: co.display().to_string(), applied: None };
        let _ = std::fs::remove_dir_all(d.join("out"));
        save_job(&d, &j)?;
        if j.kind == "refresh" {
            // start the answer from the current record, re-pinned
            let cur = std::fs::read_to_string(root.join("ontology/repos").join(format!("{key}.yaml"))).unwrap_or_default();
            let re = regex::Regex::new(r"(?m)^commit:.*$").unwrap();
            std::fs::write(d.join("out").join(format!("{key}.yaml.draft")), re.replace(&cur, format!("commit: {sha}").as_str()).to_string()).map_err(|e| e.to_string())?;
        }
        std::fs::write(d.join("PACKET.md"), packet(root, &j, &key)).map_err(|e| e.to_string())?;
        made.push(d.join("PACKET.md").display().to_string());
        log.push(format!("{repo}: pinned {} -> packet {}", &sha[..12], d.join("PACKET.md").display()));
    }
    // ---- ready answers
    let mut jobs: Vec<(String, Job)> = std::fs::read_dir(state(root))
        .map(|rd| rd.flatten().filter(|e| e.path().is_dir()).filter_map(|e| load_job(&e.path()).map(|j| (e.file_name().to_string_lossy().to_string(), j))).collect())
        .unwrap_or_default();
    jobs.retain(|(k, j)| j.phase != "done" && job_dir(root, k).join("out").join(format!("{k}.yaml")).exists());
    jobs.sort_by(|a, b| a.0.cmp(&b.0));
    let open: Vec<String> = std::fs::read_dir(state(root))
        .map(|rd| rd.flatten().filter_map(|e| load_job(&e.path()).filter(|j| j.phase != "done").map(|j| j.repo)).collect())
        .unwrap_or_default();
    if jobs.is_empty() {
        let text = format!(
            "{}{}",
            log.iter().map(|l| format!("{l}\n")).collect::<String>(),
            if open.is_empty() { "nothing to apply\n".to_string() } else { format!("waiting for agent answers ({}): write <job>/out/ per PACKET.md, then run `tfa onto update`\n", open.join(", ")) }
        );
        return Ok(Outcome::new(if made.is_empty() && open.is_empty() { "pass" } else { "waiting" }, json!({"packets": made, "open": open, "log": log}), text));
    }
    apply(root, o, jobs, log)
}

fn apply(root: &Path, o: &Opts, jobs: Vec<(String, Job)>, mut log: Vec<String>) -> Res<Outcome> {
    let queries = o.queries.clone().unwrap_or_else(|| root.join("evals/onto_search/queries.yaml"));
    // dedupe gate + baseline search quality on the current ontology
    let searcher = crate::onto_search::Searcher::open(root, true).ok().filter(|s| s.dense_ready());
    if searcher.is_none() {
        log.push("note: embedding model/index unavailable: near-duplicate gate skipped".into());
    }
    let mut staged = Vec::new();
    let mut bad = Vec::new();
    for (k, j) in &jobs {
        match stage(root, j, k, searcher.as_ref())? {
            Some(st) => {
                for w in &st.warnings {
                    log.push(format!("{}: warning: {w}", j.repo));
                }
                for r in &st.rewrites {
                    log.push(format!("{}: alias rewritten {r}", j.repo));
                }
                if st.errors.is_empty() {
                    staged.push((k.clone(), j.clone(), st));
                } else {
                    for e in &st.errors {
                        log.push(format!("{}: ERROR {e}", j.repo));
                    }
                    bad.push(j.repo.clone());
                }
            }
            None => {}
        }
    }
    drop(searcher);
    if staged.is_empty() {
        return Ok(Outcome::new("fail", json!({"rejected": bad, "log": log}), log.iter().map(|l| format!("{l}\n")).collect::<String>() + "nothing applied: fix out/ per the errors, then run `tfa onto update`\n"));
    }
    let base = if o.skip_eval { None } else { Some(crate::onto_search::eval(root, &queries)?) };
    let snap = state(root).join(".snapshot");
    snapshot(root, &snap)?;
    let mut written: Vec<(PathBuf, Option<Vec<u8>>)> = Vec::new();
    let res = transact(root, o, &staged, &queries, base.as_ref(), &mut written, &mut log);
    match res {
        Ok(Some(eval)) => {
            let _ = std::fs::remove_dir_all(&snap);
            let now = today();
            for (k, j, _) in &staged {
                let mut j = j.clone();
                j.phase = "done".into();
                j.applied = Some(now.clone());
                save_job(&job_dir(root, k), &j)?;
                let _ = std::fs::remove_file(job_dir(root, k).join("PLACE.md"));
            }
            let names: Vec<String> = staged.iter().map(|(_, j, _)| format!("{}@{}", j.repo, &j.commit[..12])).collect();
            let entry = format!("- {now} applied {} — {}\n", names.join(", "), eval);
            let lp = state(root).join("LOG.md");
            let prev = std::fs::read_to_string(&lp).unwrap_or_else(|_| "# tfa onto update log\n\n".into());
            std::fs::write(&lp, prev + &entry).map_err(|e| e.to_string())?;
            log.push(format!("applied {} ({eval})", names.join(", ")));
            let v = if bad.is_empty() { "pass" } else { "partial" };
            Ok(Outcome::new(v, json!({"applied": names, "rejected": bad, "log": log}), log.iter().map(|l| format!("{l}\n")).collect()))
        }
        Ok(None) => {
            restore(root, &snap, &written)?;
            log.push("rolled back: placements needed (PLACE.md written); answer them, then run `tfa onto update`".into());
            Ok(Outcome::new("waiting", json!({"rejected": bad, "log": log}), log.iter().map(|l| format!("{l}\n")).collect()))
        }
        Err(e) => {
            restore(root, &snap, &written)?;
            log.push(format!("ROLLED BACK: {e}"));
            Ok(Outcome::new("fail", json!({"rejected": bad, "error": e, "log": log}), log.iter().map(|l| format!("{l}\n")).collect()))
        }
    }
}

/// Apply + gates. Ok(Some(eval summary)) committed, Ok(None) waiting for placements, Err -> roll back.
fn transact(root: &Path, o: &Opts, staged: &[(String, Job, Staged)], queries: &Path, base: Option<&Outcome>, written: &mut Vec<(PathBuf, Option<Vec<u8>>)>, log: &mut Vec<String>) -> Res<Option<String>> {
    // 2. apply
    let mut catalog = std::fs::read_to_string(root.join("ontology/TECHNIQUES.md")).map_err(|e| e.to_string())?;
    if !catalog.ends_with('\n') {
        catalog.push('\n');
    }
    let canon = model::canonical(root);
    let mut added: BTreeSet<String> = BTreeSet::new();
    for (k, _, st) in staged {
        std::fs::write(root.join("ontology/repos").join(format!("{k}.yaml")), &st.record).map_err(|e| e.to_string())?;
        if let Some(a) = &st.analysis {
            let p = root.join("analyses").join(format!("{k}.md"));
            written.push((p.clone(), std::fs::read(&p).ok()));
            std::fs::write(&p, a).map_err(|e| e.to_string())?;
        }
        for c in &st.catalog {
            if !canon.contains_key(&c.id) && added.insert(c.id.clone()) {
                catalog += &format!("| {} | {} | {} |\n", c.id, c.category, c.name.trim());
            }
        }
    }
    std::fs::write(root.join("ontology/TECHNIQUES.md"), catalog).map_err(|e| e.to_string())?;
    // 3. validate, build, cards, placements
    let v = crate::validate::collect(root, true, false);
    if v.errors > 0 || v.warnings > 0 {
        let detail: Vec<&String> = v.lines.iter().filter(|l| l.starts_with("  E") || l.starts_with("  W") || l.starts_with("==")).take(12).collect();
        return Err(format!("validate --strict: {} errors, {} warnings: {}", v.errors, v.warnings, detail.iter().map(|s| s.trim()).collect::<Vec<_>>().join(" | ")));
    }
    log.push("validate --strict: 0 errors, 0 warnings".into());
    log.push(crate::aggregate::run_quiet(root).map_err(|e| format!("build: {e}"))?.lines().last().unwrap_or("").to_string());
    let cb = crate::cardbuild::build(root)?;
    log.push(cb.text.lines().next().unwrap_or("").to_string());
    let vocab = crate::placement_types::Vocab::load(&root.join(crate::native_cli::paths::VOCAB))?;
    let pdir = root.join(crate::native_cli::paths::PLACEMENT);
    let rows: Vec<&PlaceRow> = staged.iter().flat_map(|(_, _, st)| st.placement.iter()).collect();
    if !rows.is_empty() {
        let mut by: BTreeMap<&str, Vec<&PlaceRow>> = BTreeMap::new();
        for r in &rows {
            if !crate::native_cli::MODULES.contains(&r.module.as_str()) {
                return Err(format!("placement row {}: unknown module `{}`", r.id, r.module));
            }
            by.entry(r.module.as_str()).or_default().push(r);
        }
        for (m, rs) in by {
            let p = pdir.join(format!("{m}.yaml"));
            let mut pl = crate::placement_types::load_placement(&p)?;
            for r in rs {
                let place: crate::placement_types::Place = r.place.parse()?;
                pl.retain(|x| x.id != r.id);
                pl.push(crate::placement_types::Placement { id: r.id.clone(), place, note: r.note.clone().filter(|n| !n.trim().is_empty()) });
            }
            crate::onto_place::save_with_header(&p, &pl)?;
        }
        log.push(format!("placements from packets: {}", rows.len()));
    }
    let pr = crate::onto_place::reconcile(root, &vocab, &pdir, &root.join("native/fta-core/parts"), true)?;
    if pr.changes() > 0 {
        log.push(format!("onto place: {} adjustments (parts not embedding, owner vetoes, dropped)", pr.changes()));
    }
    if !pr.unplaced.is_empty() {
        let txt = place_packet(root, &pr.unplaced);
        for (k, _, _) in staged {
            std::fs::write(job_dir(root, k).join("PLACE.md"), &txt).map_err(|e| e.to_string())?;
        }
        log.push(format!("{} (module, id) pairs need a placement: {}", pr.unplaced.len(), job_dir(root, &staged[0].0).join("PLACE.md").display()));
        return Ok(None);
    }
    // 4. coverage + index
    let cov = crate::cards::coverage(root)?;
    if cov.verdict != "pass" {
        return Err(format!("card coverage: {}", cov.text.lines().last().unwrap_or("")));
    }
    let rep = crate::card_coverage::check(root, &vocab, &pdir, &root.join("native/fta-core/parts"))?;
    if !rep.ok() {
        let first: Vec<&String> = rep.unplaced.iter().chain(&rep.extra).chain(&rep.duplicate).chain(&rep.bad_word).chain(&rep.not_embedded).chain(&rep.conflicts).take(5).collect();
        return Err(format!("card coverage --placement: FAIL {first:?}"));
    }
    log.push("card coverage + placement: PASS".into());
    let ix = crate::onto_search::index(root, None, false)?;
    log.push(ix.text.clone());
    // 5. search quality must not drop
    let Some(base) = base else { return Ok(Some("eval skipped".into())) };
    let now = crate::onto_search::eval(root, queries)?;
    let (b, n) = (recalls(base), recalls(&now));
    let mut worse = Vec::new();
    let mut summary = Vec::new();
    for (scope, (b1, b5)) in &b {
        let (n1, n5) = n.get(scope).copied().unwrap_or((0.0, 0.0));
        summary.push(format!("{scope} R@1 {b1:.2}->{n1:.2} R@5 {b5:.2}->{n5:.2}"));
        if n1 + 1e-9 < *b1 || n5 + 1e-9 < *b5 {
            worse.push(scope.clone());
        }
    }
    if !worse.is_empty() && !o.skip_eval {
        return Err(format!("search eval regressed in {worse:?}: {}", summary.join("; ")));
    }
    Ok(Some(summary.join("; ")))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sources() {
        assert_eq!(parse_source("https://github.com/a/b").unwrap().0, "a/b");
        assert_eq!(parse_source("a/b.git").unwrap().0, "a/b");
        let s = "a/b@0123456789abcdef0123456789abcdef01234567";
        assert_eq!(parse_source(s).unwrap().2.as_deref(), Some("0123456789abcdef0123456789abcdef01234567"));
        assert!(parse_source("a/b@0000000000000000000000000000000000000000").is_err());
        assert!(parse_source("https://arxiv.org/abs/1").is_err());
        assert!(parse_source("ref/openai").is_err());
    }
    #[test]
    fn symbols() {
        assert_eq!(symbol_key("ppo::Loss::backward()").as_deref(), Some("backward"));
        assert_eq!(symbol_key("build_step_fn").as_deref(), Some("build_step_fn"));
        assert_eq!(symbol_key("설계 문서"), None);
        assert_eq!(symbol_key("x"), None);
    }
}
