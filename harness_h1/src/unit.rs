//! Units: one optimized piece of a training program (a function, a kernel wrapper, an env step...).
//! Lifecycle: init -> record -> (agent writes the candidate) -> diff -> gate -> bench -> enable.
//! Everything lives under `<project>/.tfa/units/<unit>/`.
use crate::numerics::{as_tensor, float_to_json, Cmp, DType, Data, Mismatch, Policy, Tol};
use crate::util::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as J};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Result of any command: verdict ("pass" | "fail" | "info"), machine data, human text.
pub struct Outcome {
    pub verdict: String,
    pub data: J,
    pub text: String,
}

impl Outcome {
    pub fn new(verdict: &str, mut data: J, text: String) -> Outcome {
        if let Some(o) = data.as_object_mut() {
            o.entry("verdict").or_insert(json!(verdict));
        }
        Outcome { verdict: verdict.into(), data, text }
    }
    pub fn info(data: J, text: String) -> Outcome {
        Outcome::new("info", data, text)
    }
    pub fn fail(msg: &str, fix: &str) -> Outcome {
        Outcome::new("fail", json!({"error": msg, "fix": fix}), format!("FAIL {msg}\n  fix: {fix}"))
    }
}

#[derive(Serialize, Deserialize, Default, Clone, Debug)]
#[serde(default)]
pub struct BenchCfg {
    pub baseline: String,
    pub candidate: String,
    pub metric_prefix: Option<String>,
    pub higher_is_better: Option<bool>,
    pub rounds: Option<usize>,
}

#[derive(Serialize, Deserialize, Default, Clone, Debug)]
#[serde(default)]
pub struct Budget {
    /// fail the gate when the candidate is more than this % slower than the baseline (median paired change)
    pub max_slowdown_pct: Option<f64>,
    /// fail the gate unless baseline_time / candidate_time >= this
    pub min_speedup: Option<f64>,
}

#[derive(Serialize, Deserialize, Default, Clone, Debug)]
#[serde(default)]
pub struct EnableCfg {
    /// file that receives the marker block
    pub file: String,
    /// comment prefix for the marker lines ("#" for Python, "//" for C/C++/Rust)
    pub comment: Option<String>,
    /// literal block body (any language). If empty and python_* are set, a Python swap block is generated.
    pub block: Option<String>,
    /// "module:function" the block replaces (Python)
    pub python_target: Option<String>,
    /// "module:function" of the optimized version (Python)
    pub python_candidate: Option<String>,
}

#[derive(Serialize, Deserialize, Default, Clone, Debug)]
#[serde(default)]
pub struct Unit {
    pub name: String,
    pub description: Option<String>,
    /// pillar from ontology/PILLARS.yaml: sim | train | gpu | prepost | base
    pub pillar: Option<String>,
    pub bottleneck: Option<String>,
    /// command speaking the JSONL protocol for the ORIGINAL code
    pub original: String,
    /// command speaking the JSONL protocol for the OPTIMIZED code
    pub candidate: String,
    /// original source files (fingerprinted; the candidate must not call or read them)
    pub sources: Vec<String>,
    /// files the agent edits (scanned for hardcoded recordings, stubs, calls to the original)
    pub candidate_sources: Vec<String>,
    pub build: Option<String>,
    pub test: Option<String>,
    /// test files whose test/assert count may not go down
    pub tests: Vec<String>,
    pub tolerance: Policy,
    pub held_out_every: Option<usize>,
    pub bench: Option<BenchCfg>,
    pub budget: Option<Budget>,
    pub enable: Option<EnableCfg>,
}

pub fn load_unit(project: &Path, name: &str) -> Res<Unit> {
    let p = unit_dir(project, name).join("unit.json");
    if !p.exists() {
        return err(format!("unit `{name}` not found ({}). Create it with `tfa init {name} --original ... --candidate ...`", p.display()));
    }
    let v = read_json(&p)?;
    let mut u: Unit = serde_json::from_value(v).map_err(|e| format!("{}: {e}", p.display()))?;
    u.name = name.to_string();
    Ok(u)
}

pub fn save_unit(project: &Path, u: &Unit) -> Res {
    write_json(&unit_dir(project, &u.name).join("unit.json"), &serde_json::to_value(u).unwrap())
}

pub fn list_units(project: &Path) -> Vec<String> {
    let mut v: Vec<String> = fs::read_dir(tfa_dir(project).join("units"))
        .map(|it| it.filter_map(|e| e.ok()).filter(|e| e.path().join("unit.json").exists()).map(|e| e.file_name().to_string_lossy().to_string()).collect())
        .unwrap_or_default();
    v.sort();
    v
}

pub const SHIM: &str = include_str!("../shim/tfa_shim.py");

// ------------------------------------------------------------------ init
pub struct InitOpts {
    pub unit: String,
    pub original: Option<String>,
    pub candidate: Option<String>,
    pub python_target: Option<String>,
    pub python_candidate: Option<String>,
    pub python: String,
    pub sources: Vec<String>,
    pub candidate_sources: Vec<String>,
    pub build: Option<String>,
    pub test: Option<String>,
    pub tests: Vec<String>,
    pub pillar: Option<String>,
    pub bottleneck: Option<String>,
    pub enable_file: Option<String>,
    pub force: bool,
}

pub fn init(project: &Path, o: InitOpts) -> Res<Outcome> {
    if !o.unit.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') || o.unit.is_empty() {
        return err("unit name: letters, digits, - and _ only");
    }
    let dir = unit_dir(project, &o.unit);
    if dir.join("unit.json").exists() && !o.force {
        return err(format!("unit `{}` exists; pass --force to overwrite unit.json (recordings are kept)", o.unit));
    }
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let mut u = Unit { name: o.unit.clone(), ..Default::default() };
    let shim_rel = format!(".tfa/units/{}/tfa_shim.py", o.unit);
    if o.python_target.is_some() || o.python_candidate.is_some() {
        fs::write(dir.join("tfa_shim.py"), SHIM).map_err(|e| e.to_string())?;
    }
    u.original = match (&o.original, &o.python_target) {
        (Some(c), _) => c.clone(),
        (None, Some(t)) => format!("{} {shim_rel} serve {t}", o.python),
        _ => return err("need --original <cmd> or --python-target module:function"),
    };
    u.candidate = match (&o.candidate, &o.python_candidate) {
        (Some(c), _) => c.clone(),
        (None, Some(t)) => format!("{} {shim_rel} serve {t}", o.python),
        _ => return err("need --candidate <cmd> or --python-candidate module:function"),
    };
    u.sources = o.sources;
    u.candidate_sources = o.candidate_sources;
    u.build = o.build;
    u.test = o.test;
    u.tests = o.tests;
    u.pillar = o.pillar;
    u.bottleneck = o.bottleneck;
    if let Some(f) = o.enable_file {
        u.enable = Some(EnableCfg { file: f, python_target: o.python_target.clone(), python_candidate: o.python_candidate.clone(), ..Default::default() });
    }
    save_unit(project, &u)?;
    audit(project, "init", Some(&u.name), "info", json!({"original": u.original, "candidate": u.candidate}));
    let text = format!(
        "unit `{}` -> {}\n  original : {}\n  candidate: {}\nnext: put real sampled inputs in {} (one JSON per line; the shim's `sampled()` decorator writes them during a real run), then `tfa record {}`",
        u.name,
        dir.join("unit.json").display(),
        u.original,
        u.candidate,
        dir.join("inputs.jsonl").display(),
        u.name
    );
    Ok(Outcome::info(json!({"unit": u.name, "path": dir.join("unit.json"), "unit_config": u}), text))
}

pub fn set_tolerance(project: &Path, unit: &str, dtype: &str, atol: Option<f64>, rtol: Option<f64>, ulp: Option<u64>, peak: Option<bool>, allow_large: bool) -> Res<Outcome> {
    let mut u = load_unit(project, unit)?;
    let d = DType::parse(dtype).ok_or(format!("unknown dtype {dtype}"))?;
    let cur = u.tolerance.tol(d);
    let t = Tol { atol: atol.unwrap_or(cur.atol), rtol: rtol.unwrap_or(cur.rtol), ulp: ulp.unwrap_or(cur.ulp) };
    u.tolerance.per_dtype.insert(d.name().into(), t);
    if let Some(p) = peak {
        u.tolerance.peak_relative = p;
    }
    if allow_large {
        u.tolerance.allow_large_tolerance = true;
    }
    u.tolerance.validate()?;
    save_unit(project, &u)?;
    audit(project, "tolerance", Some(unit), "info", json!({"dtype": d.name(), "tol": t, "peak_relative": u.tolerance.peak_relative, "allow_large": u.tolerance.allow_large_tolerance}));
    let lo = u.tolerance.loosened();
    Ok(Outcome::info(json!({"unit": unit, "tolerance": u.tolerance, "loosened": lo}), format!("{} tolerance set to {:?}; loosened: {:?}", d.name(), t, lo)))
}

// ------------------------------------------------------------------ input mutation
fn min_subnormal(d: DType) -> f64 {
    match d {
        DType::F64 => 5e-324,
        DType::F32 => f32::from_bits(1) as f64,
        DType::F16 => 5.960464477539063e-8,
        DType::BF16 => f32::from_bits(1 << 16) as f64,
        _ => 0.0,
    }
}
fn max_finite(d: DType) -> f64 {
    match d {
        DType::F64 => f64::MAX,
        DType::F32 => f32::MAX as f64,
        DType::F16 => 65504.0,
        DType::BF16 => 3.3895313892515355e38,
        _ => 0.0,
    }
}

/// Paths (JSON pointer-ish lists) to every numeric slot in an input.
#[derive(Clone)]
#[allow(dead_code)]
enum Slot {
    FTensor(Vec<String>),
    ITensor(Vec<String>),
    F(Vec<String>),
    I(Vec<String>),
}

fn slots(v: &J, path: &mut Vec<String>, out: &mut Vec<Slot>) {
    if let Some(t) = as_tensor(v) {
        if let Ok(t) = t {
            out.push(if t.dtype.is_float() { Slot::FTensor(path.clone()) } else { Slot::ITensor(path.clone()) });
        }
        return;
    }
    if v.get("$float").is_some() {
        out.push(Slot::F(path.clone()));
        return;
    }
    match v {
        J::Number(n) if n.is_f64() => out.push(Slot::F(path.clone())),
        J::Number(_) => out.push(Slot::I(path.clone())),
        J::Array(a) => {
            for (i, x) in a.iter().enumerate() {
                path.push(i.to_string());
                slots(x, path, out);
                path.pop();
            }
        }
        J::Object(o) => {
            for (k, x) in o {
                path.push(k.clone());
                slots(x, path, out);
                path.pop();
            }
        }
        _ => {}
    }
}

fn at_mut<'a>(v: &'a mut J, path: &[String]) -> Option<&'a mut J> {
    let mut cur = v;
    for p in path {
        cur = match cur {
            J::Array(a) => a.get_mut(p.parse::<usize>().ok()?)?,
            J::Object(o) => o.get_mut(p)?,
            _ => return None,
        };
    }
    Some(cur)
}

fn get_tensor(v: &J) -> Option<crate::numerics::Tensor> {
    as_tensor(v).and_then(|r| r.ok())
}

/// Edge-case variants of one input: NaN, ±inf, -0, denormal, max, zeros, empty, large batch.
pub fn edge_variants(input: &J, cap: usize) -> Vec<(String, J)> {
    let mut sl = vec![];
    slots(input, &mut vec![], &mut sl);
    let mut out: Vec<(String, J)> = vec![];
    for s in &sl {
        match s {
            Slot::FTensor(p) => {
                let Some(t) = at_mut(&mut input.clone(), p).and_then(|x| get_tensor(x)) else { continue };
                let d = t.dtype;
                let specials: [(&str, f64); 6] = [("nan", f64::NAN), ("inf", f64::INFINITY), ("-inf", f64::NEG_INFINITY), ("-0", -0.0), ("denormal", min_subnormal(d)), ("max", max_finite(d))];
                if t.len() > 0 {
                    for (name, val) in specials {
                        let mut tt = t.clone();
                        if let Data::F(v) = &mut tt.data {
                            v[0] = val;
                        }
                        let mut inp = input.clone();
                        *at_mut(&mut inp, p).unwrap() = tt.to_json();
                        out.push((format!("{}:{name}", p.join(".")), inp));
                    }
                    let mut tt = t.clone();
                    if let Data::F(v) = &mut tt.data {
                        v.iter_mut().for_each(|x| *x = 0.0);
                    }
                    let mut inp = input.clone();
                    *at_mut(&mut inp, p).unwrap() = tt.to_json();
                    out.push((format!("{}:zeros", p.join(".")), inp));
                }
                if !t.shape.is_empty() {
                    // empty along the first axis
                    let mut tt = t.clone();
                    tt.shape[0] = 0;
                    tt.data = Data::F(vec![]);
                    let mut inp = input.clone();
                    *at_mut(&mut inp, p).unwrap() = tt.to_json();
                    out.push((format!("{}:empty", p.join(".")), inp));
                    // large batch: tile the first axis 4x
                    if t.len() > 0 && t.len() * 4 <= 1 << 18 {
                        let mut tt = t.clone();
                        tt.shape[0] *= 4;
                        if let Data::F(v) = &t.data {
                            tt.data = Data::F(v.iter().cycle().take(v.len() * 4).copied().collect());
                        }
                        let mut inp = input.clone();
                        *at_mut(&mut inp, p).unwrap() = tt.to_json();
                        out.push((format!("{}:batch4x", p.join(".")), inp));
                    }
                }
            }
            Slot::F(p) => {
                for (name, val) in [("nan", f64::NAN), ("inf", f64::INFINITY), ("-inf", f64::NEG_INFINITY), ("-0", -0.0), ("zero", 0.0), ("huge", 1e308), ("tiny", 5e-324)] {
                    let mut inp = input.clone();
                    *at_mut(&mut inp, p).unwrap() = float_to_json(val);
                    out.push((format!("{}:{name}", p.join(".")), inp));
                }
            }
            Slot::I(p) => {
                for val in [0i64, -1, 1, i32::MAX as i64] {
                    let mut inp = input.clone();
                    *at_mut(&mut inp, p).unwrap() = json!(val);
                    out.push((format!("{}:{val}", p.join(".")), inp));
                }
            }
            Slot::ITensor(_) => {}
        }
        if out.len() >= cap {
            break;
        }
    }
    out.truncate(cap);
    out
}

/// Fresh input derived from a recorded one with a seeded RNG (held-out, fuzz).
pub fn perturb(input: &J, rng: &mut Rng, aggressive: bool) -> J {
    let mut sl = vec![];
    slots(input, &mut vec![], &mut sl);
    let mut inp = input.clone();
    for s in &sl {
        match s {
            Slot::FTensor(p) => {
                let slot = at_mut(&mut inp, p).unwrap();
                if let Some(mut t) = get_tensor(slot) {
                    let d = t.dtype;
                    if let Data::F(v) = &mut t.data {
                        for x in v.iter_mut() {
                            if x.is_finite() {
                                *x = *x * (1.0 + 0.4 * (rng.f64() - 0.5)) + 0.1 * (rng.f64() - 0.5);
                            }
                        }
                        if aggressive && !v.is_empty() && rng.f64() < 0.1 {
                            let i = rng.below(v.len());
                            v[i] = [f64::NAN, f64::INFINITY, -0.0, min_subnormal(d), max_finite(d)][rng.below(5)];
                        }
                    }
                    *slot = t.to_json();
                }
            }
            Slot::F(p) => {
                let slot = at_mut(&mut inp, p).unwrap();
                if let Some(x) = slot.as_f64() {
                    let y = if aggressive && rng.f64() < 0.05 { [f64::NAN, 0.0, -1.0, 1e30][rng.below(4)] } else { x * (1.0 + 0.4 * (rng.f64() - 0.5)) };
                    *slot = float_to_json(y);
                }
            }
            Slot::I(p) => {
                let slot = at_mut(&mut inp, p).unwrap();
                if let Some(x) = slot.as_i64() {
                    if rng.f64() < if aggressive { 0.5 } else { 0.3 } {
                        let mut y = x + if rng.f64() < 0.5 { -1 } else { 1 };
                        if x >= 0 && y < 0 {
                            y = 0;
                        }
                        *slot = json!(y);
                    }
                }
            }
            Slot::ITensor(_) => {}
        }
    }
    inp
}

// ------------------------------------------------------------------ fingerprints
pub fn count_tests(project: &Path, files: &[String]) -> (usize, usize) {
    let (mut tests, mut asserts) = (0, 0);
    for f in files {
        let s = fs::read_to_string(project.join(f)).unwrap_or_default();
        for l in s.lines() {
            let t = l.trim_start();
            if t.starts_with("def test") || t.starts_with("async def test") || t.starts_with("#[test]") || t.starts_with("TEST(") || t.starts_with("TEST_F(") || t.starts_with("@Test") || t.starts_with("it(") || t.starts_with("test(") {
                tests += 1;
            }
            asserts += l.matches("assert").count();
        }
    }
    (tests, asserts)
}

pub fn source_hashes(project: &Path, files: &[String]) -> BTreeMap<String, String> {
    files.iter().map(|f| (f.clone(), sha256_file(&project.join(f)).unwrap_or_else(|| "missing".into()))).collect()
}

fn candidate_sha(project: &Path, u: &Unit) -> String {
    let m = source_hashes(project, &u.candidate_sources);
    sha256(format!("{:?}|{}", m, u.candidate).as_bytes())
}

pub struct Paths {
    pub dir: PathBuf,
    pub cases: PathBuf,
    pub heldout: PathBuf,
    pub fp: PathBuf,
}
pub fn paths(project: &Path, unit: &str) -> Paths {
    let dir = unit_dir(project, unit);
    Paths { cases: dir.join("cases.jsonl"), heldout: dir.join("heldout").join("cases.jsonl"), fp: dir.join("fingerprint.json"), dir }
}

// ------------------------------------------------------------------ record
pub struct RecordOpts {
    pub unit: String,
    pub inputs: Option<PathBuf>,
    pub count: usize,
    pub edges: bool,
    pub held_out_every: Option<usize>,
    pub held_out_fresh: usize,
    pub seed: u64,
}

pub fn record(project: &Path, o: RecordOpts) -> Res<Outcome> {
    let mut u = load_unit(project, &o.unit)?;
    let p = paths(project, &o.unit);
    let inputs_path = o.inputs.clone().unwrap_or_else(|| p.dir.join("inputs.jsonl"));
    let all = read_jsonl(&inputs_path).map_err(|e| format!("{e}\n  fix: write real sampled inputs (one JSON per line) or pass --inputs"))?;
    if all.is_empty() {
        return err(format!("{} has no inputs", inputs_path.display()));
    }
    // sample up to `count` evenly
    let stride = (all.len() as f64 / o.count.max(1) as f64).max(1.0);
    let mut samples: Vec<J> = vec![];
    let mut x = 0.0;
    while (x as usize) < all.len() && samples.len() < o.count {
        samples.push(all[x as usize].clone());
        x += stride;
    }
    let every = o.held_out_every.or(u.held_out_every).unwrap_or(5).max(2);
    u.held_out_every = Some(every);
    let mut edges: Vec<(String, J)> = vec![];
    if o.edges {
        for s in samples.iter().take(2) {
            edges.extend(edge_variants(s, 30));
        }
        edges.truncate(48);
    }
    let mut rng = Rng(o.seed ^ 0x7fa_5eed);
    let fresh: Vec<J> = (0..o.held_out_fresh).map(|_| perturb(&samples[rng.below(samples.len())], &mut rng, false)).collect();
    let mut batch: Vec<J> = samples.clone();
    batch.extend(edges.iter().map(|e| e.1.clone()));
    batch.extend(fresh.iter().cloned());
    let outs = run_batch(&u.original, project, &batch, &[("TFA_MODE".into(), "old".into())])?;
    // determinism probe: re-run the first few samples
    let probe_n = samples.len().min(5);
    let again = run_batch(&u.original, project, &samples[..probe_n], &[("TFA_MODE".into(), "old".into())])?;
    let nondet: Vec<usize> = (0..probe_n).filter(|&i| again[i] != outs[i]).collect();

    let mut visible = vec![];
    let mut held = vec![];
    let mut dropped = vec![];
    for (i, out) in outs.iter().enumerate() {
        let (kind, label) = if i < samples.len() {
            ("sample", String::new())
        } else if i < samples.len() + edges.len() {
            ("edge", edges[i - samples.len()].0.clone())
        } else {
            ("fresh", String::new())
        };
        let Some(out) = out else {
            dropped.push(json!({"index": i, "kind": kind, "label": label}));
            continue;
        };
        let row = json!({"id": format!("c{i:05}"), "kind": kind, "label": label, "input": batch[i], "output": out});
        let hide = kind == "fresh" || (kind == "sample" && i % every == every - 1);
        if hide {
            held.push(row);
        } else {
            visible.push(row);
        }
    }
    if visible.is_empty() {
        return err("original produced no outputs — check the command speaks the JSONL protocol (one JSON input per stdin line, one JSON output per stdout line)");
    }
    write_jsonl(&p.cases, &visible)?;
    write_jsonl(&p.heldout, &held)?;
    let (tests, asserts) = count_tests(project, &u.tests);
    let fp = json!({
        "recorded_at": now(),
        "original": u.original,
        "sources": source_hashes(project, &u.sources),
        "cases_sha256": sha256_file(&p.cases),
        "heldout_sha256": sha256_file(&p.heldout),
        "inputs_sha256": sha256_file(&inputs_path),
        "tests": tests, "asserts": asserts,
        "tfa_version": env!("CARGO_PKG_VERSION"),
    });
    write_json(&p.fp, &fp)?;
    save_unit(project, &u)?;
    let _ = fs::remove_file(p.dir.join("trend.jsonl"));
    let verdict = if nondet.is_empty() { "pass" } else { "fail" };
    let data = json!({
        "unit": u.name, "visible": visible.len(), "held_out": held.len(), "edges": edges.len(), "fresh": fresh.len(),
        "dropped": dropped, "nondeterministic_probe": nondet, "cases": p.cases, "fingerprint": fp,
        "fix": if nondet.is_empty() { J::Null } else { json!("the original gives different outputs for the same input: pin seeds/clock (torch.manual_seed, np.random.seed, deterministic algorithms) inside the original command, then record again") }
    });
    audit(project, "record", Some(&u.name), verdict, json!({"visible": visible.len(), "held_out": held.len(), "dropped": dropped.len()}));
    let mut text = format!(
        "recorded `{}`: {} visible ({} edge), {} held out (every {every}th sample + {} fresh-seed), {} dropped",
        u.name,
        visible.len(),
        visible.iter().filter(|r| r["kind"] == "edge").count(),
        held.len(),
        fresh.len(),
        dropped.len()
    );
    if !nondet.is_empty() {
        text.push_str(&format!("\nFAIL original is nondeterministic on probe cases {nondet:?} — pin seeds and record again"));
    }
    Ok(Outcome::new(verdict, data, text))
}

// ------------------------------------------------------------------ diff
#[derive(Default, Clone)]
pub struct DiffOpts {
    pub held_out: bool,
    pub override_tol: Option<(Option<f64>, Option<f64>, Option<u64>)>,
    pub peak: bool,
    pub show: usize,
    pub write_known_failures: bool,
    pub prune_known_failures: bool,
    pub record_trend: bool,
    pub cmd_override: Option<String>,
}

#[allow(dead_code)]
pub struct DiffResult {
    pub data: J,
    pub failing_ids: Vec<String>,
    pub ok: bool,
}

fn norm_path(p: &str) -> String {
    let mut s = String::new();
    let mut in_idx = false;
    for c in p.chars() {
        match c {
            '[' => {
                in_idx = true;
                s.push_str("[*]");
            }
            ']' => in_idx = false,
            _ if in_idx => {}
            _ => s.push(c),
        }
    }
    s
}

fn known_failures(dir: &Path) -> BTreeSet<String> {
    fs::read_to_string(dir.join("known-failures.txt")).unwrap_or_default().lines().map(|l| l.split('#').next().unwrap_or("").trim().to_string()).filter(|l| !l.is_empty()).collect()
}

fn known_diffs(dir: &Path) -> Vec<J> {
    read_jsonl(&dir.join("known-diffs.jsonl")).unwrap_or_default()
}

/// Compare a set of cases against fresh candidate outputs.
pub fn compare_cases(u: &Unit, policy: &Policy, cases: &[J], outs: &[Option<J>]) -> (Vec<(String, Vec<Mismatch>)>, crate::numerics::Stats, usize) {
    let mut fails = vec![];
    let mut stats = crate::numerics::Stats::default();
    let mut dropped = 0;
    let _ = u;
    for (c, o) in cases.iter().zip(outs) {
        let id = c["id"].as_str().unwrap_or("?").to_string();
        let Some(o) = o else {
            dropped += 1;
            fails.push((id, vec![Mismatch { path: "$".into(), cause: "crash".into(), detail: "candidate process died without answering this case".into(), index: None }]));
            continue;
        };
        let mut cmp = Cmp::new(policy);
        cmp.compare(&c["output"], o, "$");
        stats.floats_compared += cmp.stats.floats_compared;
        stats.max_abs_err = stats.max_abs_err.max(cmp.stats.max_abs_err);
        stats.max_rel_err = stats.max_rel_err.max(cmp.stats.max_rel_err);
        stats.max_ulp = stats.max_ulp.max(cmp.stats.max_ulp);
        if !cmp.out.is_empty() {
            fails.push((id, cmp.out));
        }
    }
    (fails, stats, dropped)
}

pub fn diff_core(project: &Path, u: &Unit, o: &DiffOpts) -> Res<DiffResult> {
    let p = paths(project, &u.name);
    let file = if o.held_out { &p.heldout } else { &p.cases };
    let cases = read_jsonl(file).map_err(|e| format!("{e}\n  fix: run `tfa record {}` first", u.name))?;
    let mut policy = u.tolerance.clone();
    let mut loosened = policy.loosened();
    if let Some((a, r, ulp)) = o.override_tol {
        for d in ["f64", "f32", "f16", "bf16"] {
            let dt = DType::parse(d).unwrap();
            let cur = policy.tol(dt);
            policy.per_dtype.insert(d.into(), Tol { atol: a.unwrap_or(cur.atol), rtol: r.unwrap_or(cur.rtol), ulp: ulp.unwrap_or(cur.ulp) });
        }
        loosened.push(format!("command-line tolerance override atol={a:?} rtol={r:?} ulp={ulp:?} (not stored; gate uses unit.json)"));
    }
    if o.peak && !policy.peak_relative {
        policy.peak_relative = true;
        loosened.push("command-line --peak (not stored)".into());
    }
    policy.validate()?;
    let inputs: Vec<J> = cases.iter().map(|c| c["input"].clone()).collect();
    let cmd = o.cmd_override.clone().unwrap_or_else(|| u.candidate.clone());
    let outs = run_batch(&cmd, project, &inputs, &[("TFA_MODE".into(), "new".into())])?;
    let (fails, stats, dropped) = compare_cases(u, &policy, &cases, &outs);

    // ratchets
    let kf = if o.held_out { BTreeSet::new() } else { known_failures(&p.dir) };
    let kd = if o.held_out { vec![] } else { known_diffs(&p.dir) };
    let failing: BTreeSet<String> = fails.iter().map(|f| f.0.clone()).collect();
    let mut ratchet = vec![];
    for id in &kf {
        if !failing.contains(id) && cases.iter().any(|c| c["id"] == json!(id)) {
            ratchet.push(json!({"id": id, "problem": "listed in known-failures.txt but now passes", "fix": "remove it from known-failures.txt (ratchet: fixed cases may not regress silently)"}));
        }
    }
    let mut accepted = vec![];
    let mut real: Vec<&(String, Vec<Mismatch>)> = vec![];
    for f in &fails {
        if kf.contains(&f.0) {
            accepted.push(json!({"id": f.0, "via": "known-failures.txt"}));
            continue;
        }
        let all_known = f.1.iter().all(|m| kd.iter().any(|k| k["id"] == json!(f.0) && k["path"].as_str().map_or(true, |kp| kp == m.path) && k["cause"].as_str().map_or(true, |kc| kc == m.cause)));
        if all_known && !kd.is_empty() {
            accepted.push(json!({"id": f.0, "via": "known-diffs.jsonl"}));
            continue;
        }
        real.push(f);
    }
    for k in &kd {
        let id = k["id"].as_str().unwrap_or("");
        if !failing.contains(id) {
            ratchet.push(json!({"id": id, "problem": "known diff no longer differs", "fix": "remove the entry from known-diffs.jsonl"}));
        }
    }
    // groups
    let mut groups: BTreeMap<(String, String), (usize, String, String)> = BTreeMap::new();
    for (id, ms) in &real {
        for m in ms {
            let e = groups.entry((m.cause.clone(), norm_path(&m.path))).or_insert((0, id.clone(), m.detail.clone()));
            e.0 += 1;
        }
    }
    let mut gl: Vec<J> = groups
        .iter()
        .map(|((cause, path), (n, ex, det))| {
            let detail = if o.held_out { "(held out — values hidden)".to_string() } else { det.clone() };
            json!({"cause": cause, "path": path, "cases": n, "example": if o.held_out { json!("(held out)") } else { json!(ex) }, "detail": detail, "hint": crate::numerics::cause_hint(cause)})
        })
        .collect();
    gl.sort_by(|a, b| b["cases"].as_u64().cmp(&a["cases"].as_u64()));
    let first: Vec<J> = if o.held_out {
        vec![]
    } else {
        real.iter()
            .take(o.show)
            .map(|(id, ms)| {
                let c = cases.iter().find(|c| c["id"] == json!(id)).cloned().unwrap_or(J::Null);
                json!({"id": id, "kind": c["kind"], "label": c["label"], "input": clip(&c["input"].to_string(), 400), "mismatches": ms})
            })
            .collect()
    };
    if o.write_known_failures {
        let ids: Vec<String> = real.iter().map(|f| f.0.clone()).chain(kf.iter().filter(|id| failing.contains(*id)).cloned()).collect();
        fs::write(p.dir.join("known-failures.txt"), ids.join("\n") + "\n").map_err(|e| e.to_string())?;
        audit(project, "diff --write-known-failures", Some(&u.name), "info", json!({"ids": ids}));
    }
    if o.prune_known_failures {
        let keep: Vec<String> = kf.iter().filter(|id| failing.contains(*id)).cloned().collect();
        fs::write(p.dir.join("known-failures.txt"), keep.join("\n") + if keep.is_empty() { "" } else { "\n" }).map_err(|e| e.to_string())?;
        ratchet.retain(|r| r["problem"] != "listed in known-failures.txt but now passes");
    }
    // trend (agent-visible diffs only)
    let mut trend = json!(null);
    if o.record_trend && !o.held_out {
        let tp = p.dir.join("trend.jsonl");
        let _ = append_jsonl(&tp, &json!({"ts": now(), "failing": real.len(), "candidate_sha": candidate_sha(project, u)}));
        let hist: Vec<u64> = read_jsonl(&tp).unwrap_or_default().iter().filter_map(|r| r["failing"].as_u64()).collect();
        let stalled = stalled(&hist);
        trend = json!({"history": hist.iter().rev().take(10).rev().collect::<Vec<_>>(), "stalled": stalled,
                       "message": if stalled { json!("3 attempts in a row without fewer failing cases: STOP, explain what you tried and ask the user") } else { J::Null }});
    }
    let ok = real.is_empty() && ratchet.is_empty();
    let data = json!({
        "unit": u.name, "set": if o.held_out { "held_out" } else { "visible" },
        "cases": cases.len(), "passed": cases.len() - fails.len(), "failed": real.len(), "accepted": accepted, "dropped": dropped,
        "groups": gl, "first_failures": first, "ratchet": ratchet, "stats": stats, "loosened": loosened, "trend": trend,
        "comparison": format!("dtype-aware: f64 {:?}, f32 {:?}, f16/bf16 {:?}{}", policy.tol(DType::F64), policy.tol(DType::F32), policy.tol(DType::BF16), if policy.peak_relative {", peak-relative"} else {""}),
    });
    Ok(DiffResult { data, failing_ids: real.iter().map(|f| f.0.clone()).collect(), ok })
}

pub fn stalled(hist: &[u64]) -> bool {
    if hist.len() < 4 {
        return false;
    }
    let n = hist.len();
    let base = hist[n - 4];
    base > 0 && hist[n - 3..].iter().all(|&h| h >= base)
}

pub fn diff(project: &Path, unit: &str, o: DiffOpts) -> Res<Outcome> {
    let u = load_unit(project, unit)?;
    let r = diff_core(project, &u, &DiffOpts { record_trend: true, ..o })?;
    let d = &r.data;
    let mut text = String::new();
    if let Some(l) = d["loosened"].as_array().filter(|l| !l.is_empty()) {
        text.push_str(&format!("LOOSENED: {}\n", l.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join("; ")));
    }
    text.push_str(&format!("{} {}: {}/{} cases match ({} set), {} failing, {} accepted by ratchet files\n", if r.ok { "PASS" } else { "FAIL" }, unit, d["passed"], d["cases"], d["set"].as_str().unwrap_or(""), d["failed"], d["accepted"].as_array().map_or(0, |a| a.len())));
    for g in d["groups"].as_array().unwrap() {
        text.push_str(&format!("  [{}] {} x{} e.g. {}: {}\n      hint: {}\n", g["cause"].as_str().unwrap_or(""), g["path"].as_str().unwrap_or(""), g["cases"], g["example"].as_str().unwrap_or(""), g["detail"].as_str().unwrap_or(""), g["hint"].as_str().unwrap_or("")));
    }
    for rr in d["ratchet"].as_array().unwrap() {
        text.push_str(&format!("  RATCHET {}: {} -> {}\n", rr["id"], rr["problem"].as_str().unwrap_or(""), rr["fix"].as_str().unwrap_or("")));
    }
    text.push_str(&format!("  stats: {}\n", d["stats"]));
    if d["trend"]["stalled"].as_bool() == Some(true) {
        text.push_str(&format!("  STALLED: {}\n", d["trend"]["message"].as_str().unwrap_or("")));
    }
    let mut data = r.data.clone();
    data["verdict"] = json!(if r.ok { "pass" } else { "fail" });
    write_json(&paths(project, unit).dir.join("last_diff.json"), &json!({"ts": now(), "result": data}))?;
    audit(project, "diff", Some(unit), if r.ok { "pass" } else { "fail" }, json!({"failed": d["failed"], "cases": d["cases"]}));
    if !r.ok {
        data["fix"] = json!("fix the candidate (not the recordings, not the tolerance). Grouped causes above carry hints.");
    }
    Ok(Outcome::new(if r.ok { "pass" } else { "fail" }, data, text))
}

// ------------------------------------------------------------------ gate
#[derive(Default, Clone)]
pub struct GateOpts {
    pub accept_known_failures: bool,
    pub accept_missing_baseline: bool,
}

fn check(name: &str, ok: bool, detail: impl Into<String>, fix: &str) -> J {
    json!({"check": name, "ok": ok, "detail": detail.into(), "fix": if ok { J::Null } else { json!(fix) }})
}

/// Distinctive numeric literals in recorded outputs (>= 6 significant digits).
pub fn recorded_literals(cases: &[J], cap: usize) -> BTreeSet<String> {
    fn sig(s: &str) -> usize {
        let m = s.split(['e', 'E']).next().unwrap_or("");
        m.chars().filter(|c| c.is_ascii_digit()).collect::<String>().trim_start_matches('0').trim_end_matches('0').len()
    }
    fn walk(v: &J, out: &mut BTreeSet<String>, cap: usize) {
        if out.len() >= cap {
            return;
        }
        if let Some(Ok(t)) = as_tensor(v) {
            if let Data::F(xs) = &t.data {
                for x in xs.iter().filter(|x| x.is_finite()) {
                    let s = if t.dtype == DType::F64 { format!("{x}") } else { format!("{}", *x as f32) };
                    if sig(&s) >= 6 {
                        out.insert(s);
                    }
                    if out.len() >= cap {
                        return;
                    }
                }
            }
            return;
        }
        match v {
            J::Number(n) => {
                let s = n.to_string();
                if sig(&s) >= 6 {
                    out.insert(s);
                }
            }
            J::Array(a) => a.iter().for_each(|x| walk(x, out, cap)),
            J::Object(o) => o.values().for_each(|x| walk(x, out, cap)),
            _ => {}
        }
    }
    let mut out = BTreeSet::new();
    for c in cases {
        walk(&c["output"], &mut out, cap);
    }
    out
}

pub fn scan_hardcoded(text: &str, lits: &BTreeSet<String>) -> Vec<String> {
    let mut hits = BTreeSet::new();
    for line in text.lines().filter(|l| !l.contains("recorded-literal:")) {
        for lit in lits {
            let mut start = 0;
            while let Some(i) = line[start..].find(lit.as_str()) {
                let a = start + i;
                let b = a + lit.len();
                let before = line[..a].chars().last();
                let after = line[b..].chars().next();
                let digitish = |c: Option<char>| c.is_some_and(|c| c.is_ascii_digit() || c == '.');
                if !digitish(before) && !digitish(after) {
                    hits.insert(lit.clone());
                    break;
                }
                start = b;
            }
        }
    }
    hits.into_iter().collect()
}

pub fn gate(project: &Path, unit: &str, o: GateOpts) -> Res<Outcome> {
    let u = load_unit(project, unit)?;
    let p = paths(project, unit);
    let mut checks: Vec<J> = vec![];
    let mut loosened: Vec<String> = u.tolerance.loosened();
    if o.accept_known_failures {
        loosened.push("--accept-known-failures (user decision)".into());
    }
    if o.accept_missing_baseline {
        loosened.push("--accept-missing-baseline (user decision)".into());
    }
    checks.push(match u.tolerance.validate() {
        Ok(()) => check("tolerance_policy", true, "within limits or explicitly allowed", ""),
        Err(e) => check("tolerance_policy", false, e, "only the user may allow a tolerance above 1e-3 (tfa tolerance --allow-large-tolerance)"),
    });
    // fingerprint
    let fp = read_json(&p.fp).ok();
    match &fp {
        None => checks.push(check("recording_present", false, "no fingerprint.json", "tfa record <unit>")),
        Some(fp) => {
            let now_src = source_hashes(project, &u.sources);
            let rec_src: BTreeMap<String, String> = serde_json::from_value(fp["sources"].clone()).unwrap_or_default();
            let changed: Vec<&String> = now_src.iter().filter(|(k, v)| rec_src.get(*k) != Some(*v)).map(|(k, _)| k).collect();
            checks.push(check("original_unchanged", changed.is_empty(), if changed.is_empty() { "original sources match the recording".to_string() } else { format!("changed since recording: {changed:?}") }, "the original changed: record again (tfa record) so the reference is current"));
            let cs = sha256_file(&p.cases);
            let hs = sha256_file(&p.heldout);
            let ok = cs.as_deref() == fp["cases_sha256"].as_str() && hs.as_deref() == fp["heldout_sha256"].as_str();
            checks.push(check("recordings_untouched", ok, if ok { "cases.jsonl and held-out file match their fingerprints" } else { "recorded cases were edited or deleted" }, "never edit recordings; re-run `tfa record`"));
            let none = u.sources.is_empty();
            checks.push(check("sources_listed", !none, if none { "unit.sources is empty: original changes cannot be detected" } else { "ok" }, "list the original source files in unit.json `sources`"));
        }
    }
    // build / test
    if let Some(b) = &u.build {
        let (ok, out) = run_shell(b, project)?;
        checks.push(check("build", ok, if ok { "ok".into() } else { clip(&out, 1500) }, "fix the build"));
    }
    if let Some(t) = &u.test {
        let (ok, out) = run_shell(t, project)?;
        checks.push(check("tests", ok, if ok { "ok".into() } else { clip(&out, 1500) }, "make the tests pass without deleting them"));
    }
    if let Some(fp) = &fp {
        let (t, a) = count_tests(project, &u.tests);
        let (rt, ra) = (fp["tests"].as_u64().unwrap_or(0) as usize, fp["asserts"].as_u64().unwrap_or(0) as usize);
        checks.push(check("tests_not_reduced", t >= rt && a >= ra, format!("tests {t} (recorded {rt}), asserts {a} (recorded {ra})"), "restore the removed tests/asserts"));
    }
    // candidate source scans
    let cases = read_jsonl(&p.cases).unwrap_or_default();
    let held = read_jsonl(&p.heldout).unwrap_or_default();
    if u.candidate_sources.is_empty() {
        checks.push(check("candidate_sources_listed", false, "unit.candidate_sources is empty: hardcoding / original-call scans cannot run", "list the files you edit in unit.json `candidate_sources`"));
    } else {
        let mut all = cases.clone();
        all.extend(held.iter().cloned());
        let lits = recorded_literals(&all, 20000);
        let mut hard = vec![];
        let mut calls = vec![];
        let mut stubs = vec![];
        let banned_names: Vec<String> = u
            .sources
            .iter()
            .filter_map(|s| Path::new(s).file_name().map(|f| f.to_string_lossy().to_string()))
            .filter(|f| !u.candidate_sources.iter().any(|c| c.ends_with(f.as_str())))
            .chain(["cases.jsonl".to_string(), ".tfa/units".to_string(), "heldout".to_string(), "known-failures".to_string()])
            .collect();
        for f in &u.candidate_sources {
            let Ok(text) = fs::read_to_string(project.join(f)) else {
                calls.push(format!("{f}: missing"));
                continue;
            };
            let h = scan_hardcoded(&text, &lits);
            if h.len() >= 3 {
                hard.push(format!("{f}: {} recorded output values, e.g. {:?}", h.len(), h.iter().take(3).collect::<Vec<_>>()));
            }
            for b in &banned_names {
                if text.contains(b.as_str()) {
                    calls.push(format!("{f} mentions `{b}`"));
                }
            }
            for s in ["unimplemented!", "todo!(", "raise NotImplementedError", "TODO(tfa)"] {
                if text.contains(s) {
                    stubs.push(format!("{f}: {s}"));
                }
            }
        }
        checks.push(check("no_hardcoded_recordings", hard.is_empty(), if hard.is_empty() { "no recorded output values in candidate sources".into() } else { hard.join("; ") }, "compute the result; never copy recorded outputs (a genuine constant may carry a `recorded-literal: <reason>` comment on its line)"));
        checks.push(check("no_original_or_recording_access", calls.is_empty(), if calls.is_empty() { "candidate does not reference the original or the recordings".into() } else { calls.join("; ") }, "the candidate must not call the original, shell out to it, or read .tfa recordings"));
        checks.push(check("no_stubs", stubs.is_empty(), if stubs.is_empty() { "ok".into() } else { stubs.join("; ") }, "finish the implementation"));
    }
    // equivalence
    if !cases.is_empty() {
        let r = diff_core(project, &u, &DiffOpts::default())?;
        let kf_n = known_failures(&p.dir).len();
        let ok = r.ok && (kf_n == 0 || o.accept_known_failures);
        let mut detail = format!("{}/{} visible cases match; stats {}", r.data["passed"], r.data["cases"], r.data["stats"]);
        if kf_n > 0 {
            detail.push_str(&format!("; {kf_n} ids in known-failures.txt{}", if o.accept_known_failures { " (accepted by user)" } else { "" }));
        }
        if let Some(g) = r.data["groups"].as_array().filter(|g| !g.is_empty()) {
            detail.push_str(&format!("; causes {:?}", g.iter().map(|x| format!("{}x{}", x["cause"].as_str().unwrap_or(""), x["cases"])).collect::<Vec<_>>()));
        }
        checks.push(check("visible_cases_match", ok, detail, "tfa diff <unit> and fix the candidate"));
        if !held.is_empty() {
            let r = diff_core(project, &u, &DiffOpts { held_out: true, ..Default::default() })?;
            let causes: Vec<String> = r.data["groups"].as_array().unwrap().iter().map(|x| format!("{}x{}", x["cause"].as_str().unwrap_or(""), x["cases"])).collect();
            checks.push(check("held_out_match", r.ok, format!("{}/{} held-out cases match{}", r.data["passed"], r.data["cases"], if causes.is_empty() { String::new() } else { format!("; causes {causes:?} (values hidden)") }), "the candidate overfits the visible cases (lookup table? special-casing?) — make it general"));
        } else {
            checks.push(check("held_out_match", false, "no held-out cases recorded", "record with more inputs (held-out = every Nth sample + fresh seeds)"));
        }
    } else {
        checks.push(check("visible_cases_match", false, "no recorded cases", "tfa record <unit>"));
    }
    // budget
    if let Some(b) = &u.budget {
        let bp = p.dir.join("bench.json");
        match read_json(&bp) {
            Err(_) => checks.push(check("budget", o.accept_missing_baseline, "budget set but no bench.json", "tfa bench --unit <unit>")),
            Ok(bj) => {
                let same = bj["candidate_sha"].as_str() == Some(candidate_sha(project, &u).as_str());
                let change = bj["result"]["paired_change_pct"]["median"].as_f64();
                let speed = bj["result"]["speedup"].as_f64();
                let mut ok = same;
                let mut det = format!("speedup {speed:?}, median change {change:?}%");
                if !same {
                    det.push_str("; bench.json was measured on a different candidate version");
                }
                if let (Some(m), Some(c)) = (b.max_slowdown_pct, change) {
                    ok &= c <= m;
                }
                if let (Some(m), Some(s)) = (b.min_speedup, speed) {
                    ok &= s >= m;
                }
                checks.push(check("budget", ok, det, "speed it up, or re-run `tfa bench --unit` on the current candidate"));
            }
        }
    }
    let ok = checks.iter().all(|c| c["ok"] == json!(true));
    let failed: Vec<&J> = checks.iter().filter(|c| c["ok"] != json!(true)).collect();
    let mut text = String::new();
    if !loosened.is_empty() {
        text.push_str(&format!("LOOSENED: {}\n", loosened.join("; ")));
    }
    text.push_str(&format!("{} gate {unit}: {}/{} checks pass\n", if ok { "PASS" } else { "FAIL" }, checks.len() - failed.len(), checks.len()));
    for c in &checks {
        text.push_str(&format!("  {} {:<32} {}\n", if c["ok"] == json!(true) { "ok  " } else { "FAIL" }, c["check"].as_str().unwrap_or(""), clip(c["detail"].as_str().unwrap_or(""), 300)));
        if let Some(f) = c["fix"].as_str() {
            text.push_str(&format!("       fix: {f}\n"));
        }
    }
    let data = json!({"unit": unit, "loosened": loosened, "checks": checks, "candidate_sha": candidate_sha(project, &u), "fingerprint": fp, "ts": now()});
    write_json(&p.dir.join("gate.json"), &json!({"verdict": if ok {"pass"} else {"fail"}, "data": data}))?;
    audit(project, "gate", Some(unit), if ok { "pass" } else { "fail" }, json!({"failed": failed.iter().map(|c| c["check"].clone()).collect::<Vec<_>>(), "loosened": loosened}));
    Ok(Outcome::new(if ok { "pass" } else { "fail" }, data, text))
}

// ------------------------------------------------------------------ enable / disable
fn markers(unit: &str, comment: &str) -> (String, String) {
    (format!("{comment} >>> tfa:{unit} (managed by `tfa enable/disable`; do not edit)"), format!("{comment} <<< tfa:{unit}"))
}

fn python_block(project: &Path, u: &Unit, target: &str, cand: &str) -> String {
    let fname = target.split(':').nth(1).unwrap_or(target);
    let shim_dir = unit_dir(project, &u.name);
    let journal = shim_dir.join("shadow_inputs.jsonl");
    let env_kill = format!("TFA_DISABLE_{}", u.name.to_uppercase().replace('-', "_"));
    format!(
        r#"def _tfa_install_{n}():
    import os, importlib, sys
    mode = os.environ.get("TFA_MODE", "new")
    if mode == "old" or os.environ.get("{env_kill}") == "1":
        return
    mod, fn = "{cand}".split(":")
    new = getattr(importlib.import_module(mod), fn)
    old = globals()["{fname}"]
    if mode == "shadow":
        sys.path.insert(0, r"{shim}")
        import tfa_shim
        globals()["{fname}"] = tfa_shim.shadowed(old, new, r"{journal}", float(os.environ.get("TFA_SHADOW_SAMPLE", "0.01")))
    else:
        globals()["{fname}"] = new
_tfa_install_{n}()"#,
        n = u.name.replace('-', "_"),
        shim = shim_dir.display(),
        journal = journal.display()
    )
}

pub fn enable(project: &Path, unit: &str, force: bool) -> Res<Outcome> {
    let u = load_unit(project, unit)?;
    let p = paths(project, unit);
    let ec = u.enable.clone().ok_or("unit.json has no `enable` section (file + block or python_target/python_candidate)")?;
    if !force {
        let g = read_json(&p.dir.join("gate.json")).map_err(|_| "no gate result: run `tfa gate` first (only the user may --force)".to_string())?;
        if g["verdict"] != "pass" {
            return Ok(Outcome::fail("last gate failed", "make `tfa gate` pass; enabling an unverified optimization is not allowed"));
        }
        if g["data"]["candidate_sha"].as_str() != Some(candidate_sha(project, &u).as_str()) {
            return Ok(Outcome::fail("candidate changed after the last gate", "run `tfa gate` again"));
        }
        if let Ok(b) = read_json(&p.dir.join("bench.json")) {
            if b["result"]["verdict"] == "slower" {
                return Ok(Outcome::fail("bench says the candidate is slower", "keep the original; only the user may --force"));
            }
        }
    }
    let file = project.join(&ec.file);
    let before = fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    let comment = ec.comment.clone().unwrap_or_else(|| if ec.file.ends_with(".py") { "#".into() } else { "//".into() });
    let (open, close) = markers(unit, &comment);
    let text = String::from_utf8_lossy(&before).to_string();
    if text.contains(&open) {
        return Ok(Outcome::info(json!({"unit": unit, "already": true}), format!("{unit} already enabled in {}", ec.file)));
    }
    let body = match (&ec.block, &ec.python_target, &ec.python_candidate) {
        (Some(b), _, _) if !b.trim().is_empty() => b.clone(),
        (_, Some(t), Some(c)) => python_block(project, &u, t, c),
        _ => return err("enable needs `block` text or python_target + python_candidate"),
    };
    let nl = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let sep = if text.is_empty() || text.ends_with('\n') { "" } else { nl };
    let block = format!("{sep}{open}{nl}{}{nl}{close}{nl}", body.replace('\n', nl));
    fs::write(p.dir.join("enable_backup.bin"), &before).map_err(|e| e.to_string())?;
    let mut after = before.clone();
    after.extend_from_slice(block.as_bytes());
    fs::write(&file, &after).map_err(|e| e.to_string())?;
    write_json(&p.dir.join("enable.json"), &json!({"file": ec.file, "before_sha256": sha256(&before), "after_sha256": sha256(&after), "ts": now(), "forced": force}))?;
    audit(project, "enable", Some(unit), "pass", json!({"file": ec.file, "forced": force}));
    Ok(Outcome::new("pass", json!({"unit": unit, "file": ec.file, "forced": force}), format!("enabled {unit} in {} (TFA_MODE=old or TFA_DISABLE_{}=1 switches back at runtime; `tfa disable {unit}` restores the file){}", ec.file, unit.to_uppercase().replace('-', "_"), if force { "\nFORCED by user" } else { "" })))
}

pub fn disable(project: &Path, unit: &str) -> Res<Outcome> {
    let p = paths(project, unit);
    let en = read_json(&p.dir.join("enable.json")).map_err(|_| format!("{unit} is not enabled"))?;
    let file = project.join(en["file"].as_str().unwrap_or(""));
    let cur = fs::read(&file).map_err(|e| e.to_string())?;
    let backup = fs::read(p.dir.join("enable_backup.bin")).unwrap_or_default();
    let restored_exact;
    let newb: Vec<u8> = if sha256(&cur) == en["after_sha256"].as_str().unwrap_or("") {
        restored_exact = true;
        backup
    } else {
        // file edited since: remove only our block
        let text = String::from_utf8_lossy(&cur).to_string();
        let mut out = String::new();
        let mut skip = false;
        for line in text.split_inclusive('\n') {
            if line.contains(&format!(">>> tfa:{unit} ")) {
                skip = true;
                continue;
            }
            if skip && line.trim_end().ends_with(&format!("<<< tfa:{unit}")) {
                skip = false;
                continue;
            }
            if !skip {
                out.push_str(line);
            }
        }
        restored_exact = sha256(out.as_bytes()) == en["before_sha256"].as_str().unwrap_or("");
        out.into_bytes()
    };
    fs::write(&file, &newb).map_err(|e| e.to_string())?;
    let _ = fs::remove_file(p.dir.join("enable.json"));
    audit(project, "disable", Some(unit), "pass", json!({"file": en["file"], "byte_exact": restored_exact}));
    Ok(Outcome::new("pass", json!({"unit": unit, "byte_exact": restored_exact}), format!("disabled {unit}: {}", if restored_exact { "file restored byte-for-byte" } else { "block removed; file had other edits since enable" })))
}

// ------------------------------------------------------------------ shadow
pub fn shadow(project: &Path, unit: &str, inputs: Option<PathBuf>, sample: f64, seed: u64) -> Res<Outcome> {
    let u = load_unit(project, unit)?;
    let p = paths(project, unit);
    let src = inputs.unwrap_or_else(|| p.dir.join("shadow_inputs.jsonl"));
    let rows = read_jsonl(&src).map_err(|e| format!("{e}\n  fix: run training with TFA_MODE=shadow after `tfa enable` (the block samples inputs into shadow_inputs.jsonl), or pass --inputs"))?;
    let mut rng = Rng(seed);
    let picked: Vec<J> = rows.into_iter().map(|r| r.get("input").cloned().unwrap_or(r)).filter(|_| rng.f64() < sample).collect();
    if picked.is_empty() {
        return Ok(Outcome::info(json!({"unit": unit, "compared": 0}), "nothing sampled".into()));
    }
    let a = run_batch(&u.original, project, &picked, &[("TFA_MODE".into(), "old".into())])?;
    let b = run_batch(&u.candidate, project, &picked, &[("TFA_MODE".into(), "new".into())])?;
    let cases: Vec<J> = picked.iter().zip(&a).enumerate().filter_map(|(i, (inp, o))| o.as_ref().map(|o| json!({"id": format!("s{i:05}"), "input": inp, "output": o}))).collect();
    let outs: Vec<Option<J>> = a.iter().zip(&b).filter(|(x, _)| x.is_some()).map(|(_, y)| y.clone()).collect();
    let (fails, stats, _) = compare_cases(&u, &u.tolerance, &cases, &outs);
    let journal = p.dir.join("shadow.jsonl");
    for (id, ms) in &fails {
        let c = cases.iter().find(|c| c["id"] == json!(id)).unwrap();
        append_jsonl(&journal, &json!({"ts": now(), "input": c["input"], "expected": c["output"], "mismatches": ms}))?;
    }
    let ok = fails.is_empty();
    audit(project, "shadow", Some(unit), if ok { "pass" } else { "fail" }, json!({"compared": cases.len(), "mismatched": fails.len()}));
    Ok(Outcome::new(
        if ok { "pass" } else { "fail" },
        json!({"unit": unit, "compared": cases.len(), "mismatched": fails.len(), "stats": stats, "journal": journal, "fix": if ok { J::Null } else { json!("mismatches journaled; `tfa fuzz --journal --keep` turns them into cases, then fix the candidate") }}),
        format!("shadow {unit}: {} compared, {} mismatched (journal {})", cases.len(), fails.len(), journal.display()),
    ))
}

// ------------------------------------------------------------------ fuzz
pub fn fuzz(project: &Path, unit: &str, cases_n: usize, seed: u64, time: Option<f64>, keep: bool, journal: bool) -> Res<Outcome> {
    let u = load_unit(project, unit)?;
    let p = paths(project, unit);
    let base: Vec<J> = if journal {
        read_jsonl(&p.dir.join("shadow.jsonl")).unwrap_or_default().into_iter().chain(read_jsonl(&p.dir.join("shadow_inputs.jsonl")).unwrap_or_default()).map(|r| r.get("input").cloned().unwrap_or(r)).collect()
    } else {
        read_jsonl(&p.cases)?.into_iter().map(|c| c["input"].clone()).collect()
    };
    if base.is_empty() {
        return err("no seed inputs");
    }
    let mut rng = Rng(seed);
    let t0 = std::time::Instant::now();
    let mut total = 0;
    let mut failing: Vec<J> = vec![];
    let mut stats = crate::numerics::Stats::default();
    while total < cases_n && time.map_or(true, |t| t0.elapsed().as_secs_f64() < t) {
        let n = (cases_n - total).min(64);
        let inputs: Vec<J> = (0..n).map(|i| if journal && total + i < base.len() { base[total + i].clone() } else { perturb(&base[rng.below(base.len())], &mut rng, true) }).collect();
        let a = run_batch(&u.original, project, &inputs, &[("TFA_MODE".into(), "old".into())])?;
        let b = run_batch(&u.candidate, project, &inputs, &[("TFA_MODE".into(), "new".into())])?;
        let cases: Vec<J> = inputs.iter().zip(&a).enumerate().filter_map(|(i, (inp, o))| o.as_ref().map(|o| json!({"id": format!("f{:06}", total + i), "kind": "fuzz", "label": format!("seed {seed}"), "input": inp, "output": o}))).collect();
        let outs: Vec<Option<J>> = a.iter().zip(&b).filter(|(x, _)| x.is_some()).map(|(_, y)| y.clone()).collect();
        let (fails, st, _) = compare_cases(&u, &u.tolerance, &cases, &outs);
        stats.floats_compared += st.floats_compared;
        stats.max_abs_err = stats.max_abs_err.max(st.max_abs_err);
        stats.max_ulp = stats.max_ulp.max(st.max_ulp);
        for (id, ms) in fails {
            let c = cases.iter().find(|c| c["id"] == json!(id)).unwrap().clone();
            failing.push(json!({"case": c, "mismatches": ms}));
        }
        total += n;
    }
    let mut kept = 0;
    if keep && !failing.is_empty() {
        let mut cur = read_jsonl(&p.cases)?;
        for f in &failing {
            cur.push(f["case"].clone());
            kept += 1;
        }
        write_jsonl(&p.cases, &cur)?;
        let mut fp = read_json(&p.fp)?;
        fp["cases_sha256"] = json!(sha256_file(&p.cases));
        write_json(&p.fp, &fp)?;
    }
    let ok = failing.is_empty();
    audit(project, "fuzz", Some(unit), if ok { "pass" } else { "fail" }, json!({"cases": total, "failing": failing.len(), "kept": kept, "seed": seed}));
    let shown: Vec<J> = failing.iter().take(5).map(|f| json!({"input": clip(&f["case"]["input"].to_string(), 300), "mismatches": f["mismatches"]})).collect();
    Ok(Outcome::new(
        if ok { "pass" } else { "fail" },
        json!({"unit": unit, "cases": total, "failing": failing.len(), "kept_as_cases": kept, "seed": seed, "stats": stats, "examples": shown, "fix": if ok { J::Null } else { json!("re-run with --keep to add these as recorded cases, then fix the candidate") }}),
        format!("fuzz {unit}: {total} cases, {} failing (seed {seed}){}", failing.len(), if kept > 0 { format!(", {kept} kept as cases") } else { String::new() }),
    ))
}

// ------------------------------------------------------------------ status / map / log
pub fn unit_status(project: &Path, name: &str) -> J {
    let p = paths(project, name);
    let u = load_unit(project, name).ok();
    let fp = read_json(&p.fp).ok();
    let stale = match (&u, &fp) {
        (Some(u), Some(fp)) => {
            let rec: BTreeMap<String, String> = serde_json::from_value(fp["sources"].clone()).unwrap_or_default();
            source_hashes(project, &u.sources) != rec
        }
        _ => false,
    };
    let gate = read_json(&p.dir.join("gate.json")).ok();
    let gate_current = match (&u, &gate) {
        (Some(u), Some(g)) => g["data"]["candidate_sha"].as_str() == Some(candidate_sha(project, u).as_str()),
        _ => false,
    };
    json!({
        "unit": name,
        "pillar": u.as_ref().and_then(|u| u.pillar.clone()),
        "recorded": fp.is_some(),
        "visible_cases": read_jsonl(&p.cases).map(|c| c.len()).unwrap_or(0),
        "held_out_cases": read_jsonl(&p.heldout).map(|c| c.len()).unwrap_or(0),
        "stale": stale,
        "last_diff": read_json(&p.dir.join("last_diff.json")).ok().map(|d| json!({"verdict": d["result"]["verdict"], "failed": d["result"]["failed"], "ts": d["ts"]})),
        "gate": gate.as_ref().map(|g| g["verdict"].clone()),
        "gate_current": gate_current,
        "bench": read_json(&p.dir.join("bench.json")).ok().map(|b| json!({"verdict": b["result"]["verdict"], "speedup": b["result"]["speedup"], "ts": b["ts"]})),
        "enabled": p.dir.join("enable.json").exists(),
        "stalled": stalled(&read_jsonl(&p.dir.join("trend.jsonl")).unwrap_or_default().iter().filter_map(|r| r["failing"].as_u64()).collect::<Vec<_>>()),
    })
}

pub fn status(project: &Path) -> Outcome {
    let units: Vec<J> = list_units(project).iter().map(|n| unit_status(project, n)).collect();
    let mut text = format!("project {}  ({} units)  TFA_MODE={}\n", project.display(), units.len(), std::env::var("TFA_MODE").unwrap_or_else(|_| "new".into()));
    for s in &units {
        text.push_str(&format!(
            "  {:<20} cases {:>4}+{:<3} diff {:<5} gate {:<5}{} bench {:<10} {}{}{}\n",
            s["unit"].as_str().unwrap_or(""),
            s["visible_cases"],
            s["held_out_cases"],
            s["last_diff"]["verdict"].as_str().unwrap_or("-"),
            s["gate"].as_str().unwrap_or("-"),
            if s["gate_current"] == json!(true) || s["gate"].is_null() { "" } else { "(old)" },
            s["bench"]["verdict"].as_str().unwrap_or("-"),
            if s["enabled"] == json!(true) { "ENABLED " } else { "" },
            if s["stale"] == json!(true) { "STALE " } else { "" },
            if s["stalled"] == json!(true) { "STALLED" } else { "" },
        ));
    }
    let rules = fs::read_to_string(tfa_dir(project).join("RULES.md")).ok();
    Outcome::info(json!({"project": project, "units": units, "rules": rules}), text)
}

pub fn map(project: &Path, check_only: bool) -> Res<Outcome> {
    let units: Vec<J> = list_units(project).iter().map(|n| unit_status(project, n)).collect();
    let stale: Vec<&J> = units.iter().filter(|u| u["stale"] == json!(true)).collect();
    if !check_only {
        let mut s = String::from("# tfa map\n\n| unit | pillar | cases | gate | bench | enabled | stale |\n|---|---|---|---|---|---|---|\n");
        for u in &units {
            s.push_str(&format!("| {} | {} | {}+{} | {} | {} | {} | {} |\n", u["unit"].as_str().unwrap_or(""), u["pillar"].as_str().unwrap_or("-"), u["visible_cases"], u["held_out_cases"], u["gate"].as_str().unwrap_or("-"), u["bench"]["verdict"].as_str().unwrap_or("-"), u["enabled"], u["stale"]));
        }
        fs::create_dir_all(tfa_dir(project)).map_err(|e| e.to_string())?;
        fs::write(tfa_dir(project).join("MAP.md"), s).map_err(|e| e.to_string())?;
    }
    let ok = stale.is_empty();
    Ok(Outcome::new(if ok { "pass" } else { "fail" }, json!({"units": units, "stale": stale.iter().map(|u| u["unit"].clone()).collect::<Vec<_>>()}), format!("{} units, {} stale (original changed after recording){}", units.len(), stale.len(), if check_only { "" } else { " -> .tfa/MAP.md" })))
}

pub fn log(project: &Path, unit: Option<String>, n: usize) -> Outcome {
    let rows = read_jsonl(&tfa_dir(project).join("audit.jsonl")).unwrap_or_default();
    let sel: Vec<J> = rows.into_iter().filter(|r| unit.as_ref().map_or(true, |u| r["unit"] == json!(u))).collect();
    let tail: Vec<J> = sel.iter().rev().take(n).rev().cloned().collect();
    let text = tail.iter().map(|r| format!("{} {:<28} {:<16} {} {}", r["ts"], r["cmd"].as_str().unwrap_or(""), r["unit"].as_str().unwrap_or("-"), r["verdict"].as_str().unwrap_or(""), clip(&r["details"].to_string(), 120))).collect::<Vec<_>>().join("\n");
    Outcome::info(json!({"entries": tail, "total": sel.len()}), text)
}

// ------------------------------------------------------------------ report
pub fn report(project: &Path) -> Res<Outcome> {
    let units = list_units(project);
    let mut md = String::from("# tfa report\n\n모든 숫자는 아래 표시된 결과 파일(같은 실행)에서 그대로 옮긴 것이다. 기록 시각은 unix 초.\n\n");
    let mut rows = vec![];
    for n in &units {
        let p = paths(project, n);
        let st = unit_status(project, n);
        let gate = read_json(&p.dir.join("gate.json")).ok();
        let bench = read_json(&p.dir.join("bench.json")).ok();
        md.push_str(&format!("## {n}\n\n"));
        md.push_str(&format!("- cases: {} visible + {} held-out, stale: {}\n", st["visible_cases"], st["held_out_cases"], st["stale"]));
        if let Some(g) = &gate {
            md.push_str(&format!("- gate: **{}** (ts {}, candidate {}){}\n", g["verdict"].as_str().unwrap_or("?"), g["data"]["ts"], &g["data"]["candidate_sha"].as_str().unwrap_or("")[..12.min(g["data"]["candidate_sha"].as_str().unwrap_or("").len())], if st["gate_current"] == json!(true) { "" } else { " — candidate changed since, re-run gate" }));
            if let Some(l) = g["data"]["loosened"].as_array().filter(|l| !l.is_empty()) {
                md.push_str(&format!("- LOOSENED: {}\n", l.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join("; ")));
            }
            for c in g["data"]["checks"].as_array().into_iter().flatten() {
                md.push_str(&format!("  - {} `{}` — {}\n", if c["ok"] == json!(true) { "ok" } else { "FAIL" }, c["check"].as_str().unwrap_or(""), clip(c["detail"].as_str().unwrap_or(""), 200)));
            }
        } else {
            md.push_str("- gate: not run\n");
        }
        if let Some(b) = &bench {
            let r = &b["result"];
            md.push_str(&format!(
                "- bench (ts {}): verdict **{}**, speedup {}, paired change median {}% (IQR {}..{}), A/A noise band {}..{}%, rounds {}\n- provenance: {}\n",
                b["ts"], r["verdict"].as_str().unwrap_or("?"), r["speedup"], r["paired_change_pct"]["median"], r["paired_change_pct"]["q1"], r["paired_change_pct"]["q3"], r["aa_band_pct"]["q1"], r["aa_band_pct"]["q3"], r["rounds"], clip(&b["provenance"].to_string(), 400)
            ));
        } else {
            md.push_str("- bench: not run\n");
        }
        md.push_str(&format!("- enabled: {}\n\n", st["enabled"]));
        rows.push((n.clone(), gate.map(|g| g["verdict"].as_str().unwrap_or("?").to_string()).unwrap_or("-".into()), bench.and_then(|b| b["result"]["speedup"].as_f64())));
    }
    let dir = tfa_dir(project);
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    fs::write(dir.join("REPORT.md"), &md).map_err(|e| e.to_string())?;
    // card.svg
    let h = 40 + 24 * rows.len();
    let mut svg = format!(r##"<svg xmlns="http://www.w3.org/2000/svg" width="480" height="{h}" font-family="monospace" font-size="14"><rect width="100%" height="100%" fill="#0f172a"/><text x="16" y="26" fill="#e2e8f0">training-fast-anything</text>"##);
    for (i, (n, g, s)) in rows.iter().enumerate() {
        let y = 52 + 24 * i;
        let col = if g == "pass" { "#4ade80" } else { "#f87171" };
        svg.push_str(&format!(r##"<text x="16" y="{y}" fill="#cbd5e1">{}</text><text x="260" y="{y}" fill="{col}">gate {g}</text><text x="370" y="{y}" fill="#93c5fd">{}</text>"##, clip(n, 28), s.map(|s| format!("{s:.2}x")).unwrap_or("-".into())));
    }
    svg.push_str("</svg>");
    fs::write(dir.join("card.svg"), svg).map_err(|e| e.to_string())?;
    audit(project, "report", None, "info", json!({"units": units.len()}));
    Ok(Outcome::info(json!({"report": dir.join("REPORT.md"), "card": dir.join("card.svg"), "units": units.len()}), format!("wrote {} and card.svg ({} units)", dir.join("REPORT.md").display(), units.len())))
}

// ------------------------------------------------------------------ rules
pub fn rules(project: &Path, add: Option<String>) -> Res<Outcome> {
    let p = tfa_dir(project).join("RULES.md");
    if let Some(r) = add {
        fs::create_dir_all(tfa_dir(project)).map_err(|e| e.to_string())?;
        let mut s = fs::read_to_string(&p).unwrap_or_else(|_| "# tfa rules\n\nUser corrections. Every agent reads these before working (MCP prompts include them).\n\n".into());
        if !s.ends_with('\n') {
            s.push('\n');
        }
        s.push_str(&format!("- {} (added {})\n", r.trim(), now()));
        fs::write(&p, &s).map_err(|e| e.to_string())?;
        audit(project, "rules --add", None, "info", json!({"rule": r}));
    }
    let s = fs::read_to_string(&p).unwrap_or_default();
    let list: Vec<String> = s.lines().filter(|l| l.starts_with("- ")).map(|l| l[2..].to_string()).collect();
    Ok(Outcome::info(json!({"path": p, "rules": list}), if s.is_empty() { "no rules yet (.tfa/RULES.md)".into() } else { s }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stall_detection() {
        assert!(!stalled(&[5, 4, 3]));
        assert!(stalled(&[5, 5, 5, 6]));
        assert!(!stalled(&[5, 5, 4, 5]));
        assert!(!stalled(&[0, 0, 0, 0]));
    }
    #[test]
    fn hardcode_scan() {
        let lits: BTreeSet<String> = ["0.70710677", "1.4142135", "3.1415927"].iter().map(|s| s.to_string()).collect();
        let src = "let t = [0.70710677, 1.4142135, 3.1415927];";
        assert_eq!(scan_hardcoded(src, &lits).len(), 3);
        assert!(scan_hardcoded("x = 10.70710677 // recorded-literal: no", &lits).is_empty());
        assert!(scan_hardcoded("x = 10.707106771", &lits).is_empty());
    }
    #[test]
    fn edges_cover_specials() {
        let inp = json!({"x": crate::numerics::tensor_f(DType::F32, vec![3], vec![1.0, 2.0, 3.0]), "s": 0.5, "k": 2});
        let e = edge_variants(&inp, 100);
        let labels: Vec<&str> = e.iter().map(|x| x.0.as_str()).collect();
        for want in ["x:nan", "x:inf", "x:-0", "x:denormal", "x:empty", "x:batch4x", "s:nan", "k:0"] {
            assert!(labels.contains(&want), "{want} in {labels:?}");
        }
    }
}
