use crate::codegen::{self, st, Ctx, Menus};
use crate::contract_check;
use crate::contract_types::Contract;
use crate::native_cli::{paths, Env, NativeNewArgs};
use crate::placement_types::{load_placement, Place, Vocab};
use crate::result_types::SolReport;
use crate::spec_types::Spec;
use crate::status_types::{CaseStatus, ModuleStatus, Status, WRITER};
use crate::util::Outcome;
use crate::util::Res;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const TEMPLATE: &str = "rl_sim";

pub fn copy_tree(from: &Path, to: &Path) -> Res<usize> {
    let mut n = 0;
    std::fs::create_dir_all(to).map_err(|e| format!("{}: {e}", to.display()))?;
    for e in std::fs::read_dir(from).map_err(|e| format!("{}: {e}", from.display()))? {
        let e = e.map_err(|e| e.to_string())?;
        let name = e.file_name();
        if name == "target" || name == ".git" {
            continue;
        }
        let (src, dst) = (e.path(), to.join(&name));
        if src.is_dir() {
            n += copy_tree(&src, &dst)?;
        } else {
            std::fs::copy(&src, &dst).map_err(|er| format!("{}: {er}", src.display()))?;
            n += 1;
        }
    }
    Ok(n)
}

fn write(p: &Path, s: &str) -> Res {
    let code = p.extension().and_then(|x| x.to_str()).is_some_and(|x| crate::comments::CODE_EXTS.contains(&x));
    let stripped;
    let s = if code {
        stripped = crate::comments::strip(s).0;
        stripped.as_str()
    } else {
        s
    };
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    std::fs::write(p, s).map_err(|e| format!("{}: {e}", p.display()))
}

pub const MENU_CAP: usize = 20;

pub fn menus(root: &Path) -> Res<(Menus, Vec<String>)> {
    let mut notes = vec![];
    let vocab = Vocab::load(&root.join(paths::VOCAB))?;
    let mut m = Menus::default();
    for w in &vocab.slot_kinds {
        m.kind_text.insert(w.name.clone(), w.text.clone());
    }
    let index: serde_json::Value = std::fs::read_to_string(root.join("ontology/index.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    let tech = |id: &str| -> (String, usize) {
        let t = &index["techniques"][id];
        (t["name"].as_str().unwrap_or("").to_string(), t["repos"].as_array().map(|a| a.len()).unwrap_or(0))
    };
    let dir = root.join(paths::PLACEMENT);
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.extension().map(|x| x == "yaml").unwrap_or(false)).collect()).unwrap_or_default();
    files.sort();
    let mut by_card: BTreeMap<String, Vec<crate::placement_types::Placement>> = BTreeMap::new();
    for f in files {
        match load_placement(&f) {
            Ok(v) => {
                by_card.insert(f.file_stem().unwrap().to_string_lossy().to_string(), v);
            }
            Err(e) => notes.push(format!("placement skipped: {e}")),
        }
    }
    let mut cand: BTreeMap<String, BTreeMap<String, (usize, String)>> = BTreeMap::new();
    for (card, v) in &by_card {
        for p in v {
            let Place::Slot(kind) = &p.place else { continue };
            if let Some(o) = vocab.slot_owner(kind).filter(|o| *o != card) {
                if by_card.get(o).and_then(|ov| ov.iter().find(|q| q.id == p.id)).map(|q| matches!(q.place, Place::None | Place::V2) && !q.note.as_deref().unwrap_or("").starts_with("[backlog:")).unwrap_or(false) {
                    continue;
                }
            }
            let e = cand.entry(kind.clone()).or_default().entry(p.id.clone()).or_insert((0, String::new()));
            e.0 += 1;
            if e.1.is_empty() {
                e.1 = p.note.clone().unwrap_or_default().trim().replace('\n', " ");
            }
        }
    }
    for (kind, ids) in cand {
        let mut v: Vec<(String, usize, String, usize)> = ids.into_iter().map(|(id, (n, note))| {
            let (name, repos) = tech(&id);
            let d = if note.is_empty() { name } else { note };
            (id, n, d, repos)
        }).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.2.is_empty().cmp(&b.2.is_empty())).then(b.3.cmp(&a.3)).then(a.0.cmp(&b.0)));
        let more = v.len().saturating_sub(MENU_CAP);
        let mut menu: Vec<(String, String)> = v.into_iter().take(MENU_CAP).map(|(id, _, d, _)| (id, d)).collect();
        if more > 0 {
            menu.push(("…".into(), format!("{more} more placed on `{kind}` (less common): `tfa onto search \"<what this kernel needs>\"`")));
        }
        m.menu.insert(kind, menu);
    }
    for w in &vocab.parts {
        let api = std::fs::read_to_string(root.join("native/fta-core/parts").join(format!("{}.yaml", w.name)))
            .ok()
            .and_then(|t| serde_yaml::from_str::<serde_yaml::Value>(&t).ok())
            .and_then(|v| match &v["api"] {
                serde_yaml::Value::String(s) => Some(s.replace('\n', " ")),
                serde_yaml::Value::Sequence(a) => Some(a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join("; ")),
                _ => None,
            });
        m.parts.insert(w.name.clone(), (w.text.clone(), api));
    }
    Ok((m, notes))
}

pub const RELEVANT_CAP: usize = 6;
pub const DESIGN_CAP: usize = 12;

pub fn design_menu(root: &Path, spec: Option<&crate::spec_types::Spec>, why: &str) -> Res<Vec<(String, String)>> {
    let s = crate::onto_search::Searcher::open(root, true)?;
    if !s.dense_ready() {
        return Err("dense search unavailable (run `tfa onto index`)".into());
    }
    let algo = spec.map(|s| s.algo_guess.clone()).unwrap_or_default();
    let fns = spec.map(|s| s.step_fns.iter().map(|f| f.name.clone()).collect::<Vec<_>>().join(", ")).unwrap_or_default();
    let size = spec.map(|s| s.problem_size.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(", ")).unwrap_or_default();
    let mut qs = vec![
        format!("{algo} training on one GPU: step functions {fns}; problem size {size}"),
        format!("fuse the whole {algo} rollout into one persistent kernel launch, state and weights resident in shared memory"),
        format!("small {algo} problem that does not fill the GPU: batch envs per block, fewer launches"),
        format!("{algo} update: fused gradient, reduction and optimizer kernels"),
    ];
    if !why.trim().is_empty() {
        qs.push(crate::util::clip(why, 400));
    }
    let mut best: BTreeMap<String, (f32, String)> = BTreeMap::new();
    for q in &qs {
        let Some(qv) = s.embed_query(q) else { continue };
        for (id, sc, d) in s.closest_techniques(&qv, DESIGN_CAP / 2) {
            let e = best.entry(id).or_insert((f32::MIN, String::new()));
            if sc > e.0 {
                *e = (sc, crate::util::clip(&d.replace('\n', " "), 220));
            }
        }
    }
    let mut v: Vec<(String, f32, String)> = best.into_iter().map(|(id, (sc, d))| (id, sc, d)).collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    Ok(v.into_iter().take(DESIGN_CAP).map(|(id, _, d)| (id, d)).collect())
}

pub fn relevant_menus(root: &Path, c: &Contract, spec: Option<&crate::spec_types::Spec>) -> Res<BTreeMap<String, Vec<(String, String)>>> {
    let s = crate::onto_search::Searcher::open(root, true)?;
    if !s.dense_ready() {
        return Err("dense search unavailable (run `tfa onto index`)".into());
    }
    let algo = spec.map(|s| s.algo_guess.clone()).unwrap_or_default();
    let mut out = BTreeMap::new();
    for k in &c.kernels {
        let q = format!("{algo} training, GPU kernel `{}` ({} slot): {}. Reads {}; writes {}.", k.name, k.slot, k.doc.clone().unwrap_or_default(), k.reads.join(", "), k.writes.join(", "));
        let Some(qv) = s.embed_query(&q) else { continue };
        let v: Vec<(String, String)> = s.closest_techniques(&qv, RELEVANT_CAP).into_iter().map(|(id, _, d)| (id, crate::util::clip(&d.replace('\n', " "), 200))).collect();
        out.insert(k.name.clone(), v);
    }
    Ok(out)
}

fn key_numel(c: &Contract, key: &str) -> Res<(crate::contract_types::Buffer, usize, Vec<usize>)> {
    let name = key.split('[').next().unwrap_or(key);
    let b = c.buffer(name).ok_or(format!("key {key}: unknown buffer"))?.clone();
    let shape: Vec<usize> = b.shape.iter().map(|d| c.eval(d).map(|v| v as usize)).collect::<Res<_>>()?;
    let shape = if key.contains('[') { shape[1..].to_vec() } else { shape };
    Ok((b, shape.iter().product(), shape))
}

pub fn case_data(c: &Contract, project: &Path, out: &Path) -> Res<(usize, Vec<String>)> {
    let truth_p = project.join(paths::TRUTH).join("seed0.safetensors");
    if !truth_p.exists() {
        return Ok((0, vec![format!("no {}: L1 case data not written (run tfa baseline, then tfa native new --force)", paths::TRUTH)]));
    }
    let truth = st::load(&truth_p)?;
    let lowp = st::load(&project.join(paths::TRUTH_LOWP).join("seed0.safetensors")).ok();
    let rng = st::load(&project.join(paths::RNG).join("seed0.safetensors")).ok();
    let mut notes = vec![];
    if lowp.is_none() {
        notes.push("no truth_lowp: L1 tolerance falls back to 1e-5 relative".into());
    }
    let mut n = 0;
    for cs in &c.l1_cases {
        match one_case(c, cs, &truth, lowp.as_ref(), rng.as_ref(), &mut notes) {
            Ok((ts, meta)) => {
                let dir = &c.modules[&cs.module].dir;
                st::save(&out.join(dir).join("tests/cases").join(format!("{}.safetensors", cs.name)), &ts, &meta)?;
                n += 1;
            }
            Err(e) => notes.push(format!("{e} (its L1 fails until fixed)")),
        }
    }
    Ok((n, notes))
}

pub fn case_problems(c: &Contract, project: &Path) -> Vec<String> {
    let Ok(truth) = st::load(&project.join(paths::TRUTH).join("seed0.safetensors")) else { return vec![] };
    let rng = st::load(&project.join(paths::RNG).join("seed0.safetensors")).ok();
    let mut out = vec![];
    for cs in &c.l1_cases {
        if let Err(e) = one_case(c, cs, &truth, None, rng.as_ref(), &mut vec![]) {
            out.push(e);
        }
    }
    out
}

type CaseFile = (BTreeMap<String, st::T>, BTreeMap<String, String>);

fn one_case(
    c: &Contract,
    cs: &crate::contract_types::L1Case,
    truth: &BTreeMap<String, st::T>,
    lowp: Option<&BTreeMap<String, st::T>>,
    rng: Option<&BTreeMap<String, st::T>>,
    notes: &mut Vec<String>,
) -> Res<CaseFile> {
    let mut ts = BTreeMap::new();
    let mut meta = BTreeMap::new();
    meta.insert("case".to_string(), cs.name.clone());
    meta.insert("module".to_string(), cs.module.clone());
    meta.insert("index".to_string(), cs.index.to_string());
    let get = |name: &str| truth.get(name).ok_or(format!("case {}: truth tensor {name} not recorded in truth/seed0", cs.name));
    for (k, tname) in &cs.inputs {
        let (b, numel, shape) = key_numel(c, k)?;
        let v = get(tname)?.f64s()?;
        if v.len() != numel {
            return Err(format!("case {}: {k} needs {numel} elements, {tname} has {}", cs.name, v.len()));
        }
        ts.insert(format!("in/{k}"), st::T::from_f64(b.dtype, shape, &v));
    }
    for (k, tname) in &cs.expect {
        let (_, numel, shape) = key_numel(c, k)?;
        let v = get(tname)?.f64s()?;
        if v.len() != numel {
            return Err(format!("case {}: {k} needs {numel} elements, {tname} has {}", cs.name, v.len()));
        }
        ts.insert(format!("expect/{k}"), st::T::from_f64(crate::contract_types::DType::F64, shape.clone(), &v));
        if let Some(l) = lowp.and_then(|l| l.get(tname)) {
            ts.insert(format!("lowp/{k}"), st::T::from_f64(crate::contract_types::DType::F64, shape, &l.f64s()?));
        }
    }
    for kn in &cs.run {
        for site in c.kernel(kn).map(|k| k.rng.clone()).unwrap_or_default() {
            let call = cs.rng_calls.get(&site).copied().unwrap_or(0);
            let name = format!("{site}@{call}");
            match rng.and_then(|r| r.get(&name)) {
                Some(t) => {
                    let v = t.f64s()?;
                    ts.insert(format!("rng/{site}"), st::T::from_f64(crate::contract_types::DType::F64, vec![v.len()], &v));
                    meta.insert(format!("rng_call/{site}"), call.to_string());
                }
                None => notes.push(format!("case {}: no recorded draws {name}", cs.name)),
            }
        }
    }
    Ok((ts, meta))
}

pub fn initial_status(c: &Contract) -> Status {
    let mut modules: BTreeMap<String, ModuleStatus> = BTreeMap::new();
    for cs in &c.l1_cases {
        modules.entry(cs.module.clone()).or_default().cases.push(CaseStatus { name: cs.name.clone(), layer: "L1".into(), pass: false, last_fail: None });
    }
    let r = modules.entry("runner".into()).or_default();
    r.cases.push(CaseStatus { name: "l2/seed0".into(), layer: "L2".into(), pass: false, last_fail: None });
    r.cases.push(CaseStatus { name: "l3".into(), layer: "L3".into(), pass: false, last_fail: None });
    Status { modules, written_by: WRITER.into(), at: crate::util::now() }
}

fn git(dir: &Path, args: &[&str]) -> Res<String> {
    let o = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(["-c", "user.name=tfa", "-c", "user.email=tfa@localhost", "-c", "core.autocrlf=false", "-c", "commit.gpgsign=false"])
        .args(args)
        .output()
        .map_err(|e| format!("git: {e}"))?;
    if !o.status.success() {
        return Err(format!("git {}: {}", args.join(" "), String::from_utf8_lossy(&o.stderr).trim()));
    }
    Ok(String::from_utf8_lossy(&o.stdout).to_string())
}

pub fn commit_all(native: &Path, msg: &str) -> Res<bool> {
    if !native.join(".git").exists() {
        git(native, &["init", "-q", "-b", "main"])?;
    }
    git(native, &["add", "-A"])?;
    if git(native, &["status", "--porcelain"])?.trim().is_empty() {
        return Ok(false);
    }
    git(native, &["commit", "-q", "-m", msg])?;
    Ok(true)
}

pub fn run(env: &Env, a: &NativeNewArgs) -> Res<Outcome> {
    let root = env.plugin_root()?;
    let out = env.path(&a.out);
    let cpath = env.path(&a.contract);
    let c = Contract::load(&cpath)?;
    let spath = env.path(&a.spec);
    let spec = if spath.exists() { Some(Spec::load(&spath)?) } else { None };
    let vocab = Vocab::load(&root.join(paths::VOCAB))?;
    let tech = contract_check::technique_ids(&root.join("ontology/index.json"), Some(&root.join("ontology/TECHNIQUES.md")))?;
    let probs = contract_check::well_formed(&c, spec.as_ref(), &vocab, &tech);
    if !probs.is_empty() {
        let text = contract_check::render(&probs, &cpath) + "\nfix the contract (tfa contract check), then tfa native new";
        return Ok(Outcome::new("fail", json!({"error": "contract check failed", "problems": probs}), text));
    }
    if out.join("Cargo.toml").exists() && !a.force {
        return Ok(Outcome::fail(&format!("{} already generated", out.display()), "tfa native new --force regenerates everything except slot files"));
    }
    let (mut menus, mut notes) = menus(&root)?;
    match relevant_menus(&root, &c, spec.as_ref()) {
        Ok(pk) => menus.per_kernel = pk,
        Err(e) => notes.push(format!("slot menus by slot kind: {e}")),
    }
    let sol: Option<SolReport> = crate::result_types::load(&env.path(paths::SOL)).ok();
    if sol.is_none() {
        notes.push("no .tfa/sol.json: slot headers carry contract traffic only (run tfa sol, then --force)".into());
    }
    let ctx = Ctx { menus: &menus, sol: sol.as_ref(), env_dim: "n_env" };
    let files = codegen::generate(&c, &ctx)?;
    let mut slot_notes = String::new();
    for f in files.iter().filter(|f| f.slot) {
        let (_, n) = crate::comments::strip(&f.content);
        let text: Vec<String> = n.iter().flat_map(|c| c.lines().map(|l| l.trim().trim_start_matches("/*").trim_end_matches("*/").trim_start_matches("//").trim_start_matches(['/', '!', '*']).to_string()).collect::<Vec<_>>()).collect();
        slot_notes += &format!("### {}\n\n```text\n{}\n```\n\n", f.path, text.join("\n").trim());
    }
    crate::bootstrap::bootstrap(&env.project)?;
    let spec_doc = env.path(paths::SPEC_DOC);
    let md = std::fs::read_to_string(&spec_doc).unwrap_or_else(|_| crate::glossary::SPEC_SKELETON.to_string());
    let md = crate::glossary::replace_section(&md, "Kernel slots", &format!("Generated by `tfa native new` from the contract (design, predicted us, buffers, technique menu per slot).\n\n{slot_notes}"));
    if let Some(d) = spec_doc.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    std::fs::write(&spec_doc, md).map_err(|e| format!("{}: {e}", spec_doc.display()))?;

    let src_native = root.join("native");
    for d in ["fta-core", "fta-core-build"] {
        let dst = out.join(d);
        if dst.exists() {
            std::fs::remove_dir_all(&dst).map_err(|e| format!("{}: {e}", dst.display()))?;
        }
        copy_tree(&src_native.join(d), &dst)?;
    }
    let tpl = src_native.join("templates").join(TEMPLATE);
    for f in ["gen/build.rs", "gen/src/lib.rs", "gen/src/cuda.rs", "gen/src/st.rs", "gen/src/l1.rs", "app/src/main.rs", ".gitignore", "run", "run.cmd"] {
        let t = std::fs::read_to_string(tpl.join(f)).map_err(|e| format!("template {f}: {e}"))?;
        write(&out.join(f), &t)?;
    }
    let mod_build = std::fs::read_to_string(tpl.join("module/build.rs")).map_err(|e| format!("template module/build.rs: {e}"))?;
    for m in codegen::slot_modules(&c) {
        let d = c.modules[&m].dir.trim_end_matches('/').to_string();
        let depth = d.split('/').filter(|p| !p.is_empty()).count();
        write(&out.join(&d).join("build.rs"), &mod_build.replace("{{gen_header}}", &format!("{}gen/contract_gen.cuh", "../".repeat(depth))))?;
    }
    let (mut gen_n, mut slots_new, mut slots_kept) = (0, 0, 0);
    let old_h = std::fs::read_to_string(out.join("gen/contract_gen.cuh")).unwrap_or_default();
    let new_h = files.iter().find(|f| f.path == "gen/contract_gen.cuh").map(|f| f.content.clone()).unwrap_or_default();
    let args_of = |h: &str, f: &str| -> Option<String> {
        let k = Path::new(f).file_stem()?.to_str()?;
        let head = format!("struct {}Args {{", codegen::camel(k));
        let a = h.find(&head)?;
        Some(h[a..a + h[a..].find("};")?].to_string())
    };
    let mut slots_reset = vec![];
    for f in &files {
        let p = out.join(&f.path);
        let changed = f.slot && args_of(&old_h, &f.path).is_some_and(|o| Some(o) != args_of(&new_h, &f.path));
        if changed && p.exists() {
            slots_reset.push(f.path.clone());
        } else if f.slot && p.exists() {
            slots_kept += 1;
            continue;
        }
        write(&p, &f.content)?;
        if f.slot {
            slots_new += 1;
        } else {
            gen_n += 1;
        }
    }
    let (cases, cnotes) = case_data(&c, &env.project, &out)?;
    notes.extend(cnotes);
    let status = initial_status(&c);
    status.save(&out.join("status.json"))?;
    let mut text = vec![format!(
        "native new: {} ({} slots new, {} kept, {} generated files, {} L1 case files, {} modules)",
        out.display(),
        slots_new,
        slots_kept,
        gen_n,
        cases,
        codegen::slot_modules(&c).len()
    )];
    if !slots_reset.is_empty() {
        text.push(format!("argument structs changed, slots regenerated empty: {}", slots_reset.join(", ")));
    }
    let committed = commit_all(&out, if slots_kept > 0 { "tfa native new --force (regenerated from contract)" } else { "tfa native new" })?;
    let mut wts = vec![];
    if a.worktrees {
        let base = env.path(paths::WORKTREES);
        for m in codegen::slot_modules(&c) {
            let wt = base.join(&m);
            if wt.exists() {
                wts.push(format!("{m} (exists)"));
                continue;
            }
            std::fs::create_dir_all(&base).map_err(|e| e.to_string())?;
            git(&out, &["worktree", "add", "-q", "-B", &format!("wt/{m}"), &wt.to_string_lossy(), "main"])?;
            wts.push(m);
        }
        text.push(format!("worktrees: {} under {}", wts.join(", "), paths::WORKTREES));
    }
    text.push(format!("status: {} (all false; only tfa verify updates it)", out.join("status.json").display()));
    for n in notes.iter().take(5) {
        text.push(format!("note: {n}"));
    }
    text.push("next: workers fill <module>/kernels/*.cu; cargo test -p fta-<module>; tfa verify".into());
    text.truncate(10);
    Ok(Outcome::new(
        "pass",
        json!({"out": out.display().to_string(), "slots_new": slots_new, "slots_kept": slots_kept, "generated": gen_n, "cases": cases,
               "modules": codegen::slot_modules(&c), "worktrees": wts, "committed": committed, "notes": notes}),
        text.join("\n"),
    ))
}
