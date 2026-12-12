use crate::model::*;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

pub struct Use<'a> {
    pub rec: &'a RepoRec,
    pub tech: &'a Tech,
}

pub struct TechAgg<'a> {
    pub id: String,
    pub names: BTreeMap<String, usize>,
    pub categories: BTreeMap<String, usize>,
    pub bottlenecks: BTreeSet<String>,
    pub uses: Vec<Use<'a>>,
    pub any_new: bool,
    /// canonical (category, name) from ontology/TECHNIQUES.md — wins over the per-repo fields
    pub canon: Option<(String, String)>,
}

impl<'a> TechAgg<'a> {
    /// Canonical one-line name (TECHNIQUES.md); else the most used per-repo name.
    pub fn name(&self) -> String {
        if let Some((_, n)) = self.canon.as_ref().filter(|c| !c.1.is_empty()) {
            return n.clone();
        }
        top(&self.names).unwrap_or_else(|| self.id.clone())
    }
    /// Canonical category (TECHNIQUES.md); else the most used per-repo category.
    pub fn category(&self) -> String {
        if let Some((c, _)) = self.canon.as_ref().filter(|c| !c.0.is_empty()) {
            return c.clone();
        }
        top(&self.categories).unwrap_or_else(|| "?".into())
    }
    pub fn repo_count(&self) -> usize {
        self.uses.iter().map(|u| &u.rec.repo).collect::<BTreeSet<_>>().len()
    }
}

/// Most frequent key; ties go to the shortest, then the lexicographically first — never to the
/// iteration order (`max_by_key` returns the *last* maximum, i.e. the alphabetically last sentence).
pub fn top(m: &BTreeMap<String, usize>) -> Option<String> {
    m.iter()
        .min_by(|a, b| b.1.cmp(a.1).then(a.0.chars().count().cmp(&b.0.chars().count())).then(a.0.cmp(b.0)))
        .map(|(k, _)| k.clone())
}

pub fn aggregate<'a>(recs: &'a [RepoRec]) -> BTreeMap<String, TechAgg<'a>> {
    aggregate_with(recs, &BTreeMap::new())
}

pub fn aggregate_with<'a>(recs: &'a [RepoRec], canon: &BTreeMap<String, (String, String)>) -> BTreeMap<String, TechAgg<'a>> {
    let mut out: BTreeMap<String, TechAgg> = BTreeMap::new();
    for r in recs {
        for t in &r.techniques {
            let a = out.entry(t.id.clone()).or_insert_with(|| TechAgg {
                id: t.id.clone(),
                names: BTreeMap::new(),
                categories: BTreeMap::new(),
                bottlenecks: BTreeSet::new(),
                uses: vec![],
                any_new: false,
                canon: canon.get(&t.id).cloned(),
            });
            if let Some(n) = &t.name {
                *a.names.entry(n.clone()).or_default() += 1;
            }
            if let Some(c) = &t.category {
                *a.categories.entry(c.clone()).or_default() += 1;
            }
            a.bottlenecks.extend(t.bottlenecks.iter().cloned());
            a.any_new |= t.new.unwrap_or(false);
            a.uses.push(Use { rec: r, tech: t });
        }
    }
    out
}

fn cell(s: &str) -> String {
    s.replace('|', "\\|").replace('\n', " ")
}

pub fn run(root: &Path) -> anyhow_lite::Result {
    let t = run_quiet(root)?;
    println!("{t}");
    Ok(())
}

/// `run` without printing: returns the summary (and notes) as text.
pub fn run_quiet(root: &Path) -> anyhow_lite::Result<String> {
    let mut notes: Vec<String> = Vec::new();
    let recs: Vec<RepoRec> = load_records(root).into_iter().filter_map(|l| l.rec.ok()).collect();
    let known = known_ids(root);
    let canon = canonical(root);
    let aggs = aggregate_with(&recs, &canon);
    let added = append_catalog(root, &aggs, &canon)?;
    let tdir = root.join("ontology").join("techniques");
    let ddir = root.join("docs");
    let _ = fs::remove_dir_all(&tdir);
    fs::create_dir_all(&tdir)?;
    fs::create_dir_all(&ddir)?;

    // ---- per-technique pages
    for a in aggs.values() {
        let mut s = String::new();
        writeln!(s, "# {} (`{}`)\n", a.name(), a.id)?;
        writeln!(s, "- 분류: `{}`", a.category())?;
        writeln!(
            s,
            "- 병목: {}",
            a.bottlenecks.iter().map(|b| format!("`{b}`")).collect::<Vec<_>>().join(", ")
        )?;
        writeln!(s, "- 사용 저장소: {}개{}\n", a.repo_count(), if known.contains(&a.id) { "" } else { " · 씨앗 목록에 없는 새 기법" })?;
        let title = a.name();
        let other: Vec<&String> = a.names.keys().filter(|n| **n != title).collect();
        if !other.is_empty() {
            writeln!(s, "다른 이름: {}\n", other.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" / "))?;
        }
        writeln!(s, "## 사례\n")?;
        for u in &a.uses {
            let ev: Vec<String> = u
                .tech
                .evidence
                .iter()
                .filter_map(|e| {
                    let p = e.path.as_deref()?;
                    let sym = ovs(&e.symbol);
                    let label = if sym.is_empty() { p.to_string() } else { format!("{p} · {sym}") };
                    Some(format!("[{}]({})", label, blob_url(&u.rec.repo, &u.rec.commit, p)))
                })
                .collect();
            match analysis_rel(root, &file_key(&u.rec.repo)) {
                Some(a) => writeln!(s, "### [{}](../../{a})\n", u.rec.repo)?,
                None => writeln!(s, "### {}\n", u.rec.repo)?,
            }
            if !ev.is_empty() {
                writeln!(s, "- 근거: {}", ev.join(", "))?;
            }
            if let Some(e) = &u.tech.effect {
                writeln!(s, "- 효과: {}", vs(e))?;
            }
            if let Some(t) = &u.tech.training_use {
                writeln!(s, "- 학습에 쓰는 법: {t}")?;
            }
            for p in &u.tech.pitfalls {
                writeln!(s, "- 함정: {}", vs(p))?;
            }
            if let Some(x) = &u.tech.excerpt {
                if !x.trim().is_empty() {
                    writeln!(s, "\n```\n{}\n```", x.trim_end())?;
                }
            }
            writeln!(s)?;
        }
        fs::write(tdir.join(format!("{}.md", a.id)), s)?;
    }

    // ---- catalog by category
    let vocab = load_vocab(root);
    write_schema_vocab(root, &vocab)?;
    let mut by_cat: BTreeMap<String, Vec<&TechAgg>> = BTreeMap::new();
    for a in aggs.values() {
        by_cat.entry(a.category()).or_default().push(a);
    }
    let mut s = String::from("# 기법 카탈로그 (분류별)\n\n`tfa build`가 생성. 저장소 수 = 이 기법이 근거와 함께 확인된 저장소 수.\n\n");
    let mut cats: Vec<String> = vocab.categories.clone();
    for c in by_cat.keys() {
        if !cats.contains(c) {
            cats.push(c.clone());
        }
    }
    for c in &cats {
        let Some(list) = by_cat.get_mut(c) else { continue };
        list.sort_by(|x, y| y.repo_count().cmp(&x.repo_count()).then(x.id.cmp(&y.id)));
        writeln!(s, "## {c}\n\n| 기법 | 이름 | 병목 | 저장소 |\n|---|---|---|---|")?;
        for a in list.iter() {
            writeln!(
                s,
                "| [`{}`](../ontology/techniques/{}.md) | {} | {} | {} |",
                a.id,
                a.id,
                cell(&a.name()),
                a.bottlenecks.iter().cloned().collect::<Vec<_>>().join(", "),
                a.repo_count()
            )?;
        }
        writeln!(s)?;
    }
    fs::write(ddir.join("CATALOG.md"), s)?;

    // ---- bottleneck index
    let mut by_b: BTreeMap<String, Vec<&TechAgg>> = BTreeMap::new();
    for a in aggs.values() {
        for b in &a.bottlenecks {
            by_b.entry(b.clone()).or_default().push(a);
        }
    }
    let mut s = String::from("# 병목 → 기법 색인\n\n증상(병목)에서 시작해 쓸 기법을 찾는다. 저장소 수가 많은 순.\n\n");
    for b in &vocab.bottlenecks {
        let Some(list) = by_b.get_mut(b) else { continue };
        list.sort_by(|x, y| y.repo_count().cmp(&x.repo_count()).then(x.id.cmp(&y.id)));
        writeln!(s, "## {b}\n")?;
        for a in list.iter() {
            writeln!(s, "- [`{}`](../ontology/techniques/{}.md) {} ({}개)", a.id, a.id, a.name(), a.repo_count())?;
        }
        writeln!(s)?;
    }
    fs::write(ddir.join("BOTTLENECKS.md"), s)?;

    // ---- pillars (시뮬 · 학습 · GPU · 전처리/후처리 · 바닥)
    if let Ok(txt) = fs::read_to_string(root.join("ontology").join("PILLARS.yaml")) {
        let p: Pillars = serde_yaml::from_str(&txt)?;
        let mut s = String::from("# 큰 갈래별 기법\n\n`ontology/PILLARS.yaml` 기준으로 `tfa build`가 생성. 기법 하나가 여러 절에 나올 수 있다. 저장소 수가 많은 순.\n\n");
        for pl in &p.pillars {
            writeln!(s, "- [{}](#{})", pl.title, pl.id)?;
        }
        writeln!(s)?;
        for pl in &p.pillars {
            writeln!(s, "<a id=\"{}\"></a>\n## {}\n\n{}\n", pl.id, pl.title, pl.intro)?;
            for sec in &pl.sections {
                let mut list: Vec<&TechAgg> = aggs
                    .values()
                    .filter(|a| {
                        sec.categories.contains(&a.category())
                            || a.categories.keys().any(|c| sec.categories.contains(c))
                            || a.bottlenecks.iter().any(|b| sec.bottlenecks.contains(b))
                    })
                    .collect();
                list.sort_by(|x, y| y.repo_count().cmp(&x.repo_count()).then(x.id.cmp(&y.id)));
                writeln!(s, "### {} ({}개)\n", sec.title, list.len())?;
                for a in list {
                    writeln!(s, "- [`{}`](../ontology/techniques/{}.md) {} ({}개)", a.id, a.id, cell(&a.name()), a.repo_count())?;
                }
                writeln!(s)?;
            }
        }
        fs::write(ddir.join("PILLARS.md"), s)?;
        let cats: BTreeSet<&String> = p.pillars.iter().flat_map(|pl| pl.sections.iter().flat_map(|x| x.categories.iter())).collect();
        let bots: BTreeSet<&String> = p.pillars.iter().flat_map(|pl| pl.sections.iter().flat_map(|x| x.bottlenecks.iter())).collect();
        let miss: Vec<&String> = vocab.categories.iter().filter(|c| !cats.contains(c)).chain(vocab.bottlenecks.iter().filter(|b| !bots.contains(b))).collect();
        if !miss.is_empty() {
            notes.push(format!("note: PILLARS.yaml covers no section for {} vocab words: {}", miss.len(), miss.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")));
        }
    }

    // ---- speed claims
    let mut s = String::from("# 속도 주장 모음\n\n저장소가 스스로 발표한 수치. 재현하지 않음.\n\n| 저장소 | 원문 | 장비 | 정밀도 | 규모 | 한 스텝 | 환산 | 주의 |\n|---|---|---|---|---|---|---|---|\n");
    for r in &recs {
        for c in &r.speed_claims {
            writeln!(
                s,
                "| [{}](../analyses/{}.md) | {} | {} | {} | {} | {} | {} | {} |",
                r.repo,
                file_key(&r.repo),
                cell(c.quote.as_deref().unwrap_or("")),
                cell(&ovs(&c.hardware)),
                cell(c.precision.as_deref().unwrap_or("")),
                cell(&ovs(&c.scale)),
                cell(&ovs(&c.step_definition)),
                cell(&ovs(&c.normalized)),
                cell(&c.caveats.iter().map(vs).collect::<Vec<_>>().join("; "))
            )?;
        }
    }
    fs::write(ddir.join("SPEED_CLAIMS.md"), s)?;

    // ---- anti-patterns
    let mut s = String::from("# 반면교사 모음\n\n| 저장소 | 내용 | 근거 |\n|---|---|---|\n");
    for r in &recs {
        for a in &r.anti_patterns {
            writeln!(
                s,
                "| [{}](../analyses/{}.md) | {} | {} |",
                r.repo,
                file_key(&r.repo),
                cell(a.desc.as_deref().unwrap_or("")),
                cell(&ovs(&a.evidence))
            )?;
        }
    }
    fs::write(ddir.join("ANTI_PATTERNS.md"), s)?;

    // ---- coverage + new-id review list
    let mut rel: BTreeMap<String, usize> = BTreeMap::new();
    let mut dom: BTreeMap<String, usize> = BTreeMap::new();
    for r in &recs {
        *rel.entry(r.relevance.clone().unwrap_or_default()).or_default() += 1;
        for d in &r.domains {
            *dom.entry(d.clone()).or_default() += 1;
        }
    }
    let mut s = format!(
        "# 커버리지\n\n- 저장소 기록: {}개\n- 기법: {}개 (씨앗 목록 {}개)\n- 속도 주장: {}개\n\n## 관련도\n\n",
        recs.len(),
        aggs.len(),
        known.len(),
        recs.iter().map(|r| r.speed_claims.len()).sum::<usize>()
    );
    for (k, v) in &rel {
        writeln!(s, "- {k}: {v}")?;
    }
    writeln!(s, "\n## 분야\n")?;
    let mut dv: Vec<_> = dom.into_iter().collect();
    dv.sort_by(|a, b| b.1.cmp(&a.1));
    for (k, v) in dv {
        writeln!(s, "- {k}: {v}")?;
    }
    writeln!(s, "\n## 씨앗 목록에 없는 기법 (병합 검토 대상)\n\n| id | 이름 | 분류 | 저장소 |\n|---|---|---|---|")?;
    for a in aggs.values().filter(|a| !known.contains(&a.id)) {
        let repos: BTreeSet<&String> = a.uses.iter().map(|u| &u.rec.repo).collect();
        writeln!(
            s,
            "| `{}` | {} | {} | {} |",
            a.id,
            cell(&a.name()),
            a.category(),
            repos.into_iter().cloned().collect::<Vec<_>>().join(", ")
        )?;
    }
    fs::write(ddir.join("COVERAGE.md"), s)?;

    // ---- machine-readable graph
    let techs: serde_json::Map<String, serde_json::Value> = aggs
        .values()
        .map(|a| {
            (
                a.id.clone(),
                json!({
                    "name": a.name(),
                    "category": a.category(),
                    "bottlenecks": a.bottlenecks,
                    "repos": a.uses.iter().map(|u| u.rec.repo.clone()).collect::<BTreeSet<_>>(),
                    "seed": known.contains(&a.id),
                }),
            )
        })
        .collect();
    let repos: Vec<serde_json::Value> = recs
        .iter()
        .map(|r| {
            json!({
                "repo": r.repo, "commit": r.commit, "relevance": r.relevance,
                "domains": r.domains, "summary": r.summary,
                "techniques": r.techniques.iter().map(|t| t.id.clone()).collect::<Vec<_>>(),
                "speed_claims": r.speed_claims.len(),
            })
        })
        .collect();
    let idx = json!({ "version": 1, "repos": repos, "techniques": techs });
    fs::write(root.join("ontology").join("index.json"), serde_json::to_string_pretty(&idx)?)?;

    notes.push(format!(
        "built: {} repos, {} techniques ({} outside seed list, {added} appended to TECHNIQUES.md), docs/ + ontology/techniques/ + ontology/index.json",
        recs.len(),
        aggs.len(),
        aggs.keys().filter(|k| !known.contains(*k)).count()
    ));
    Ok(notes.join("\n"))
}

const SCHEMA_MARK: &str = "<!-- 아래는 `tfa build` 가 ontology/vocab.yaml 에서 생성한다. 손으로 고치지 말고 vocab.yaml 을 고칠 것. -->";

/// The vocabulary lists of ontology/SCHEMA.md are generated from ontology/vocab.yaml (the single
/// source); category descriptions already written in SCHEMA.md are kept.
fn write_schema_vocab(root: &Path, v: &Vocab) -> anyhow_lite::Result {
    let p = root.join("ontology").join("SCHEMA.md");
    let Ok(old) = fs::read_to_string(&p) else { return Ok(()) };
    let cut = old.find(SCHEMA_MARK).or_else(|| old.find("## DOMAINS")).unwrap_or(old.len());
    let mut desc: BTreeMap<String, String> = BTreeMap::new();
    for l in old[cut..].lines() {
        if let Some((k, d)) = l.strip_prefix("- ").and_then(|x| x.split_once(" — ")) {
            desc.insert(k.trim().to_string(), d.trim().to_string());
        }
    }
    let mut s = old[..cut].trim_end().to_string();
    write!(s, "\n\n{SCHEMA_MARK}\n\n")?;
    for (h, list) in [("RELEVANCE", &v.relevance), ("PRECISION", &v.precision), ("VERIFICATION_KINDS", &v.verification_kinds), ("DOMAINS", &v.domains), ("BOTTLENECKS", &v.bottlenecks)] {
        writeln!(s, "## {h}\n{}\n", list.join(", "))?;
    }
    writeln!(s, "## CATEGORIES (기법 분류)")?;
    for c in &v.categories {
        match desc.get(c) {
            Some(d) => writeln!(s, "- {c} — {d}")?,
            None => writeln!(s, "- {c}")?,
        }
    }
    fs::write(&p, s)?;
    Ok(())
}

/// TECHNIQUES.md is the catalog (single source of truth for id, category, one-line name). Ids that
/// appear in records but not in it are appended with the deterministic per-repo fallback, so the
/// catalog never lags the records. Returns the number of rows appended.
fn append_catalog(root: &Path, aggs: &BTreeMap<String, TechAgg>, canon: &BTreeMap<String, (String, String)>) -> anyhow_lite::Result<usize> {
    let missing: Vec<&TechAgg> = aggs.values().filter(|a| !canon.contains_key(&a.id)).collect();
    if missing.is_empty() {
        return Ok(0);
    }
    let p = root.join("ontology").join("TECHNIQUES.md");
    let mut s = fs::read_to_string(&p).unwrap_or_default();
    if !s.ends_with('\n') {
        s.push('\n');
    }
    for a in &missing {
        writeln!(s, "| {} | {} | {} |", a.id, a.category(), cell(&a.name()))?;
    }
    fs::write(&p, s)?;
    Ok(missing.len())
}

pub mod anyhow_lite {
    pub type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;
}
