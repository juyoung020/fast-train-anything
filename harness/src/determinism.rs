use crate::contract_types::Contract;
use crate::kbench::{gpu_skip_reason, native_bin, run_native, skipped, stage_cases};
use crate::native_cli::{paths, Env, VerifyArgs};
use crate::result_types::{self as rt, StagedCases, VerifyDone};
use crate::util::Outcome;
use crate::util::Res;
use crate::verify::st;
use serde_json::{json, Value as J};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const DIR: &str = ".tfa/determinism";

#[derive(Debug, Clone, PartialEq)]
pub struct BitDiff {
    pub case: String,
    pub tensor: String,
    pub index: usize,
    pub a: f64,
    pub b: f64,
    pub a_bits: String,
    pub b_bits: String,
    pub differing: usize,
    pub numel: usize,
}

fn hex(b: &[u8]) -> String {
    b.iter().rev().map(|x| format!("{x:02x}")).collect()
}

pub fn compare_tensors(case: &str, a: &st::Tensors, b: &st::Tensors) -> Result<Option<BitDiff>, String> {
    for (name, ta) in a {
        let Some(tb) = b.get(name) else {
            return Err(format!("{case}: tensor {name} missing in the second run"));
        };
        if ta.dtype != tb.dtype || ta.shape != tb.shape {
            return Err(format!("{case}: tensor {name} changed dtype/shape between runs"));
        }
        if ta.data == tb.data {
            continue;
        }
        let w = ta.dtype.bytes().max(1);
        let mut first = None;
        let mut n = 0usize;
        for (i, (x, y)) in ta.data.chunks(w).zip(tb.data.chunks(w)).enumerate() {
            if x != y {
                n += 1;
                first.get_or_insert(i);
            }
        }
        let i = first.unwrap_or(0);
        return Ok(Some(BitDiff {
            case: case.into(),
            tensor: name.clone(),
            index: i,
            a: ta.get(i),
            b: tb.get(i),
            a_bits: hex(&ta.data[i * w..(i + 1) * w]),
            b_bits: hex(&tb.data[i * w..(i + 1) * w]),
            differing: n,
            numel: ta.numel(),
        }));
    }
    for name in b.keys() {
        if !a.contains_key(name) {
            return Err(format!("{case}: tensor {name} missing in the first run"));
        }
    }
    Ok(None)
}

pub fn compare_dirs(a: &Path, b: &Path, cases: &[String]) -> Result<Option<BitDiff>, String> {
    for c in cases {
        let pa = a.join(format!("{c}.safetensors"));
        let pb = b.join(format!("{c}.safetensors"));
        match (pa.exists(), pb.exists()) {
            (false, false) => continue,
            (true, false) | (false, true) => return Err(format!("{c}: output written in only one run")),
            _ => {}
        }
        let ta = st::read(&pa)?;
        let tb = st::read(&pb)?;
        if let Some(d) = compare_tensors(c, &ta, &tb)? {
            return Ok(Some(d));
        }
    }
    Ok(None)
}

pub fn kernel_of(c: Option<&Contract>, run: &[String], tensor: &str) -> String {
    let names: Vec<&str> = c.map(|c| c.kernels.iter().map(|k| k.name.as_str()).collect()).unwrap_or_default();
    if let Some((head, _)) = tensor.split_once('/') {
        if names.contains(&head) || names.is_empty() {
            return head.to_string();
        }
    }
    if let Some(c) = c {
        let last = tensor.rsplit('/').next().unwrap_or(tensor);
        let buf = last.split(['[', '@']).next().unwrap_or(last);
        if let Some(k) = run.iter().rev().find(|k| c.kernels.iter().any(|x| &x.name == *k && x.writes.iter().any(|w| w == buf))) {
            return k.clone();
        }
        if let Some(k) = c.kernels.iter().find(|x| x.writes.iter().any(|w| w == buf)) {
            return k.name.clone();
        }
    }
    run.join(",")
}

pub fn shape_kernels(native: &Path) -> Vec<String> {
    let mut out = vec![];
    let mut stack = vec![native.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().to_string();
            if p.is_dir() {
                if name != "target" && name != "gen" && !name.starts_with('.') && name != "fta-core" {
                    stack.push(p);
                }
            } else if name.ends_with(".cu") {
                if let Ok(t) = std::fs::read_to_string(&p) {
                    if t.contains("fta_gen_block(") {
                        out.push(name.trim_end_matches(".cu").to_string());
                    }
                }
            }
        }
    }
    out.sort();
    out
}

fn diff_json(d: &BitDiff, kernel: &str) -> J {
    json!({"case": d.case, "buffer": d.tensor, "kernel": kernel, "first_index": d.index, "a": d.a, "b": d.b, "a_bits": d.a_bits, "b_bits": d.b_bits, "differing": d.differing, "numel": d.numel})
}

pub fn run(env: &Env, a: &VerifyArgs) -> Res<Outcome> {
    if let Some(why) = gpu_skip_reason() {
        return Ok(skipped("verify --determinism", &why));
    }
    let layers: Vec<&str> = a.layers.iter().map(|s| s.as_str()).filter(|l| *l == "L1" || *l == "L2").collect();
    let layers = if layers.is_empty() { "L1,L2".to_string() } else { layers.join(",") };
    let base = env.path(DIR);
    let in_rel = PathBuf::from(DIR).join("in");
    let mut extra: Vec<String> = vec![];
    if let Some(m) = &a.module {
        extra.extend(["--module".to_string(), m.clone()]);
    }
    if let Some(c) = &a.case {
        extra.extend(["--case".to_string(), c.clone()]);
    }
    let n = stage_cases(env, &in_rel, &layers, &extra)?;
    let staged: StagedCases = rt::load(&env.path(&in_rel).join("cases.json"))?;
    let names: Vec<String> = staged.cases.iter().map(|c| c.name.clone()).collect();
    let bin = native_bin(env, &a.run);
    let flags = a.flags_off.clone().unwrap_or_default();
    let in_s = env.path(&in_rel).to_string_lossy().to_string();
    let mut runs: Vec<(&str, PathBuf, Option<VerifyDone>)> = vec![];
    for (name, alt) in [("repeat_a", false), ("repeat_b", false), ("launch_shape", true)] {
        let out = base.join(name);
        let _ = std::fs::remove_dir_all(&out);
        let mut envs: Vec<(&str, String)> = vec![("FTA_VERIFY_IN", in_s.clone()), ("FTA_VERIFY_OUT", out.to_string_lossy().to_string()), ("FTA_OFF", flags.clone()), ("FTA_REPLAY_MODULES", String::new())];
        if alt {
            envs.push(("FTA_BLOCK_ALT", "1".into()));
        }
        let r = run_native(env, &bin, &["--fta-verify".to_string()], &envs, 1800.0)?;
        let done: Option<VerifyDone> = rt::load(&out.join("DONE")).ok();
        if done.is_none() {
            return Ok(Outcome::fail(&format!("{name}: {} --fta-verify wrote no DONE: {}", bin.display(), crate::util::clip(r.stderr.trim(), 300)), "make tfa verify --run native/run pass to run first"));
        }
        runs.push((name, out, done));
    }
    let contract = Contract::load(&env.path(&a.contract)).ok();
    let run_of: BTreeMap<String, Vec<String>> = staged.cases.iter().map(|c| (c.name.clone(), c.run.clone())).collect();
    let mut checks = vec![];
    let mut first: Option<J> = None;
    for (label, x, y) in [("repeat", 0usize, 1usize), ("launch_shape", 0, 2)] {
        let r = compare_dirs(&runs[x].1, &runs[y].1, &names);
        let v = match r {
            Ok(None) => json!({"check": label, "equal": true}),
            Ok(Some(d)) => {
                let k = kernel_of(contract.as_ref(), run_of.get(&d.case).map(|v| v.as_slice()).unwrap_or(&[]), &d.tensor);
                let j = diff_json(&d, &k);
                first.get_or_insert(json!({"check": label, "diff": j.clone()}));
                json!({"check": label, "equal": false, "diff": j})
            }
            Err(e) => {
                first.get_or_insert(json!({"check": label, "error": e.clone()}));
                json!({"check": label, "equal": false, "error": e})
            }
        };
        checks.push(v);
    }
    let in_process = runs.iter().all(|r| r.2.as_ref().map(|d| d.deterministic).unwrap_or(false));
    let errors: BTreeMap<String, String> = runs.iter().flat_map(|r| r.2.as_ref().map(|d| d.errors.clone()).unwrap_or_default()).collect();
    let shape = shape_kernels(&env.path(paths::NATIVE));
    let pass = first.is_none() && in_process && errors.is_empty();
    let data = json!({"cases": n, "layers": layers, "checks": checks, "first_difference": first, "in_process_l1_repeat_equal": in_process, "errors": errors, "launch_shape_kernels": shape, "dir": DIR});
    let p = base.join("report.json");
    let _ = std::fs::create_dir_all(&base);
    std::fs::write(&p, serde_json::to_string_pretty(&data).unwrap_or_default()).map_err(|e| e.to_string())?;
    let mut t = vec![format!("verify --determinism: {}  {n} cases ({layers}), 2 repeat runs + 1 launch-shape run (FTA_BLOCK_ALT=1)", if pass { "PASS" } else { "FAIL" })];
    for c in &checks {
        if c["equal"] == true {
            t.push(format!("  {}: bitwise equal", c["check"].as_str().unwrap_or("")));
        } else if let Some(d) = c.get("diff") {
            t.push(format!(
                "  {}: DIFFERS case {} buffer {} kernel {} first index {} ({} vs {}, bits {} vs {}), {}/{} elements differ",
                c["check"].as_str().unwrap_or(""),
                d["case"].as_str().unwrap_or(""),
                d["buffer"].as_str().unwrap_or(""),
                d["kernel"].as_str().unwrap_or(""),
                d["first_index"],
                d["a"],
                d["b"],
                d["a_bits"].as_str().unwrap_or(""),
                d["b_bits"].as_str().unwrap_or(""),
                d["differing"],
                d["numel"]
            ));
        } else {
            t.push(format!("  {}: {}", c["check"].as_str().unwrap_or(""), c["error"].as_str().unwrap_or("")));
        }
    }
    if !in_process {
        t.push("  runner: an L1 case ran twice in one process gave different bytes (DONE.deterministic = false)".into());
    }
    if !errors.is_empty() {
        t.push(format!("  runner errors: {}", errors.keys().take(5).cloned().collect::<Vec<_>>().join(", ")));
    }
    if shape.is_empty() {
        t.push("  note: no slot calls fta_gen_block -> the launch-shape run used the same block sizes".into());
    } else {
        t.push(format!("  launch-shape variant (block/2) applied to: {}", shape.join(", ")));
    }
    if !pass {
        t.push("  hint: float atomics, unordered reductions or block-size-dependent partial sums -> use a fixed-order reduction (fta-core reduce) or integer accumulation".into());
    }
    t.push(format!("  details: {}/report.json", DIR));
    Ok(Outcome::new(if pass { "pass" } else { "fail" }, data, t.join("\n")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract_types::DType;

    fn f32s(v: &[f32]) -> st::T {
        st::T { dtype: DType::F32, shape: vec![v.len()], data: v.iter().flat_map(|x| x.to_le_bytes()).collect() }
    }

    fn atomic_sum(vals: &[f32], order: &[usize]) -> f32 {
        let mut acc = 0.0f32;
        for &i in order {
            acc += vals[i];
        }
        acc
    }

    #[test]
    fn catches_atomic_order_difference_that_tolerance_accepts() {
        let vals: Vec<f32> = (0..4096).map(|i| ((i * 7919 % 1000) as f32) * 1.0e-3 + 1.0e4 * ((i % 3) as f32 - 1.0)).collect();
        let fwd: Vec<usize> = (0..vals.len()).collect();
        let mut shuffled = fwd.clone();
        let mut s = 12345u64;
        for i in (1..shuffled.len()).rev() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            shuffled.swap(i, (s >> 33) as usize % (i + 1));
        }
        let a = atomic_sum(&vals, &fwd);
        let b = atomic_sum(&vals, &shuffled);
        assert_ne!(a.to_bits(), b.to_bits(), "fixture must model a nondeterministic float atomic");
        assert!(((a - b) as f64).abs() <= 1e-3 * (a.abs() as f64) + 1.0, "within a verify tolerance");
        let d = tempdir("det_atomic");
        let (da, db) = (d.join("a"), d.join("b"));
        let mut ta = st::Tensors::new();
        ta.insert("loss_stats".into(), f32s(&[1.0, a, 3.0]));
        ta.insert("ep_ret".into(), f32s(&[5.0, 6.0]));
        let mut tb = ta.clone();
        tb.insert("loss_stats".into(), f32s(&[1.0, b, 3.0]));
        st::write(&da.join("ppo_loss_t0.safetensors"), &ta).unwrap();
        st::write(&db.join("ppo_loss_t0.safetensors"), &tb).unwrap();
        st::write(&da.join("sim_t0.safetensors"), &ta).unwrap();
        st::write(&db.join("sim_t0.safetensors"), &ta).unwrap();
        let cases = vec!["sim_t0".to_string(), "ppo_loss_t0".to_string()];
        let diff = compare_dirs(&da, &db, &cases).unwrap().expect("bitwise difference must be reported");
        assert_eq!(diff.case, "ppo_loss_t0");
        assert_eq!(diff.tensor, "loss_stats");
        assert_eq!(diff.index, 1);
        assert_eq!(diff.differing, 1);
        assert_ne!(diff.a_bits, diff.b_bits);
        assert!(compare_dirs(&da, &da, &cases).unwrap().is_none());
    }

    #[test]
    fn attributes_buffer_to_writing_kernel() {
        let c = Contract::parse(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/cartpole_ppo/contract.yaml")).unwrap()).unwrap();
        let k = c.kernels.iter().find(|k| !k.writes.is_empty()).unwrap();
        let buf = k.writes[0].clone();
        assert_eq!(kernel_of(Some(&c), &[k.name.clone()], &buf), k.name);
        assert_eq!(kernel_of(Some(&c), &[], &format!("{}/out/{buf}", k.name)), k.name);
        assert_eq!(kernel_of(None, &["x".into(), "y".into()], "zz"), "x,y");
    }

    #[test]
    fn missing_output_in_one_run_is_an_error() {
        let d = tempdir("det_missing");
        let mut ta = st::Tensors::new();
        ta.insert("y".into(), f32s(&[1.0]));
        st::write(&d.join("a").join("c.safetensors"), &ta).unwrap();
        std::fs::create_dir_all(d.join("b")).unwrap();
        assert!(compare_dirs(&d.join("a"), &d.join("b"), &["c".to_string()]).is_err());
    }

    fn tempdir(n: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("tfa_{n}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }
}

pub const JOB_DIR: &str = ".tfa/final/prof/job";

pub fn from_job(dir: &Path) -> Outcome {
    let files = crate::graphcheck::job_file(dir, "outputs_");
    let rows: Vec<(String, String)> = files.iter().filter_map(|f| Some((f.display().to_string(), std::fs::read_to_string(f).ok()?.trim().to_string()))).collect();
    let data = json!({"dir": dir.display().to_string(), "launches": rows.iter().map(|(f, h)| json!({"file": f, "outputs": h})).collect::<Vec<_>>()});
    if rows.len() < 2 {
        return Outcome::new("skip", data, format!("determinism: {} of 2 launches (end-measurement plain launch, clean end-check launch) wrote outputs in {}; not measured", rows.len(), dir.display()));
    }
    let head = |t: &str| t.lines().next().unwrap_or("").to_string();
    let bufs = |t: &str| -> std::collections::BTreeMap<String, String> { t.lines().filter_map(|l| l.strip_prefix("buf ")).filter_map(|l| l.split_once(' ')).map(|(a, b)| (a.to_string(), b.to_string())).collect() };
    let norm = |t: &str| t.replace(" regions true", "").replace(" regions false", "");
    let equal = rows.iter().all(|r| norm(&r.1) == norm(&rows[0].1));
    let differ: Vec<String> = if equal { vec![] } else {
        let b0 = bufs(&rows[0].1);
        let mut d: Vec<String> = rows[1..].iter().flat_map(|r| { let b = bufs(&r.1); b0.iter().filter(|(k, v)| b.get(*k).is_some_and(|x| x != *v)).map(|(k, _)| k.clone()).collect::<Vec<_>>() }).collect();
        d.sort();
        d.dedup();
        d
    };
    let mut data = data;
    data["differing_buffers"] = json!(differ);
    Outcome::new(if equal { "pass" } else { "fail" }, data, format!("determinism: the {} launches (end-measurement plain launch, clean end-check launch; same seed) {}", rows.len(),
        if equal { "wrote equal outputs".to_string() } else { format!("wrote different outputs: {}{}", rows.iter().map(|r| head(&r.1)).collect::<Vec<_>>().join(" vs "), if differ.is_empty() { String::new() } else { format!("; buffers that differ: {}", differ.join(", ")) }) }))
}
