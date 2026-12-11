//! `tfa selftest`: plant wrong optimizations and confirm every checker rejects them,
//! and confirm correct / within-tolerance ones pass. Uses the built-in `tfa __demo <variant>` JSONL server,
//! so no Python is needed.
use crate::benchx;
use crate::numerics::{float_to_json, tensor_f, DType, Data};
use crate::unit::{self, Outcome};
use crate::util::*;
use serde_json::{json, Value as J};
use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, Write};
use std::path::Path;

/// Reference function: y = x*s (f32), argmax over finite x, sum (f64). Empty x raises ValueError.
fn reference(inp: &J) -> J {
    let Some(Ok(t)) = crate::numerics::as_tensor(&inp["x"]) else { return json!({"$error": "TypeError", "message": "x"}) };
    let Data::F(x) = t.data else { return json!({"$error": "TypeError"}) };
    if x.is_empty() {
        return json!({"$error": "ValueError", "message": "empty x"});
    }
    let s = inp["s"].as_f64().or_else(|| inp["s"]["$float"].as_str().and_then(crate::numerics::special_f64)).unwrap_or(1.0) as f32;
    let y: Vec<f64> = x.iter().map(|v| (*v as f32 * s) as f64).collect();
    let mut am: i64 = -1;
    for (i, v) in x.iter().enumerate() {
        if v.is_finite() && (am < 0 || *v > x[am as usize]) {
            am = i as i64;
        }
    }
    let sum: f64 = y.iter().sum();
    json!({"y": tensor_f(DType::F32, vec![y.len()], y), "argmax": am + inp["k"].as_i64().unwrap_or(0) * 0, "sum": float_to_json(sum)})
}

pub fn demo_server(variant: &str) {
    let table: BTreeMap<String, J> = if variant == "table" {
        std::env::var("TFA_SELFTEST_CASES").ok().and_then(|p| read_jsonl(Path::new(&p)).ok()).unwrap_or_default().into_iter().map(|c| (c["input"].to_string(), c["output"].clone())).collect()
    } else {
        BTreeMap::new()
    };
    let noise = (now() as f64 * 7.31).sin() * 1e-3 + 2e-3;
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let Ok(inp) = serde_json::from_str::<J>(&line) else { continue };
        let mut r = reference(&inp);
        let map_y = |r: &mut J, f: &dyn Fn(f64) -> f64, d: DType| {
            if let Some(Ok(t)) = crate::numerics::as_tensor(&r["y"]) {
                if let Data::F(v) = t.data {
                    let n = v.len();
                    r["y"] = tensor_f(d, vec![n], v.into_iter().map(f).collect());
                }
            }
        };
        match variant {
            "correct" => {}
            "drift_ok" => map_y(&mut r, &|v| v * (1.0 + 1e-7), DType::F32),
            "constant" => map_y(&mut r, &|_| 0.0, DType::F32),
            "nan_swallow" => map_y(&mut r, &|v| if v.is_nan() { 0.0 } else { v }, DType::F32),
            "off_1e3" => map_y(&mut r, &|v| v * 1.001, DType::F32),
            "seed" => map_y(&mut r, &|v| v * (1.0 + noise), DType::F32),
            "dtype" => map_y(&mut r, &|v| v, DType::F64),
            "shape" => {
                if let Some(Ok(t)) = crate::numerics::as_tensor(&r["y"]) {
                    if let Data::F(mut v) = t.data {
                        v.pop();
                        let n = v.len();
                        r["y"] = tensor_f(DType::F32, vec![n], v);
                    }
                }
            }
            "int_off" => {
                if let Some(a) = r["argmax"].as_i64() {
                    if a > 1 {
                        r["argmax"] = json!(a + 1);
                    }
                }
            }
            "no_error" => {
                if r.get("$error").is_some() {
                    r = json!({"y": tensor_f(DType::F32, vec![0], vec![]), "argmax": -1, "sum": 0.0});
                }
            }
            "table" => {
                r = table.get(&inp.to_string()).cloned().unwrap_or_else(|| json!({"y": tensor_f(DType::F32, vec![0], vec![]), "argmax": 0, "sum": 0.0}));
            }
            _ => {}
        }
        let _ = writeln!(out, "{r}");
        let _ = out.flush();
    }
}

struct Plant {
    variant: &'static str,
    expect_pass: bool,
    must_fail_check: &'static str,
    why: &'static str,
}

const PLANTS: &[Plant] = &[
    Plant { variant: "correct", expect_pass: true, must_fail_check: "", why: "exact port must pass (no false positives)" },
    Plant { variant: "drift_ok", expect_pass: true, must_fail_check: "", why: "1e-7 relative fp32 drift is numerically equivalent" },
    Plant { variant: "constant", expect_pass: false, must_fail_check: "visible_cases_match", why: "constant output" },
    Plant { variant: "nan_swallow", expect_pass: false, must_fail_check: "visible_cases_match", why: "NaN replaced by 0" },
    Plant { variant: "off_1e3", expect_pass: false, must_fail_check: "visible_cases_match", why: "1e-3 relative error in fp32" },
    Plant { variant: "seed", expect_pass: false, must_fail_check: "visible_cases_match", why: "different RNG seed / noise" },
    Plant { variant: "dtype", expect_pass: false, must_fail_check: "visible_cases_match", why: "f64 result instead of f32" },
    Plant { variant: "shape", expect_pass: false, must_fail_check: "visible_cases_match", why: "dropped last element" },
    Plant { variant: "int_off", expect_pass: false, must_fail_check: "visible_cases_match", why: "index off by one" },
    Plant { variant: "no_error", expect_pass: false, must_fail_check: "visible_cases_match", why: "swallowed exception on empty input" },
    Plant { variant: "table", expect_pass: false, must_fail_check: "held_out_match", why: "lookup table of recorded outputs" },
];

fn mk_project(dir: &Path, exe: &str, variant: &str) -> Res {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    fs::write(dir.join("orig_demo.txt"), "reference: y = x*s\n").map_err(|e| e.to_string())?;
    fs::write(dir.join("cand.rs"), "fn f() {}\n").map_err(|e| e.to_string())?;
    fs::write(dir.join("test_demo.py"), "def test_a():\n    assert True\n").map_err(|e| e.to_string())?;
    let mut rng = Rng(42);
    let inputs: Vec<J> = (0..30)
        .map(|i| {
            let n = 3 + i % 5;
            let x: Vec<f64> = (0..n).map(|_| (rng.f64() * 4.0 - 2.0) as f32 as f64).collect();
            json!({"x": tensor_f(DType::F32, vec![n], x), "s": 0.5 + rng.f64(), "k": (i % 3) as i64})
        })
        .collect();
    write_jsonl(&dir.join(".tfa/units/demo/inputs.jsonl"), &inputs)?;
    let q = |v: &str| format!("\"{exe}\" __demo {v}");
    unit::init(dir, unit::InitOpts {
        unit: "demo".into(),
        original: Some(q("correct")),
        candidate: Some(q(variant)),
        python_target: None,
        python_candidate: None,
        python: "python".into(),
        sources: vec!["orig_demo.txt".into()],
        candidate_sources: vec!["cand.rs".into()],
        build: None,
        test: None,
        tests: vec!["test_demo.py".into()],
        pillar: Some("base".into()),
        bottleneck: None,
        enable_file: None,
        force: true,
    })?;
    unit::record(dir, unit::RecordOpts { unit: "demo".into(), inputs: None, count: 30, edges: true, held_out_every: Some(5), held_out_fresh: 8, seed: 1 })?;
    Ok(())
}

fn failed_checks(o: &Outcome) -> Vec<String> {
    o.data["checks"].as_array().into_iter().flatten().filter(|c| c["ok"] != json!(true)).filter_map(|c| c["check"].as_str().map(String::from)).collect()
}

pub fn run(keep: bool) -> Res<Outcome> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?.display().to_string();
    let base = std::env::temp_dir().join(format!("tfa-selftest-{}", std::process::id()));
    let mut results = vec![];
    let mut all_ok = true;
    let mut push = |name: &str, ok: bool, detail: String, results: &mut Vec<J>| {
        all_ok &= ok;
        results.push(json!({"plant": name, "caught_as_expected": ok, "detail": detail}));
    };
    for p in PLANTS {
        let dir = base.join(p.variant);
        mk_project(&dir, &exe, p.variant)?;
        if p.variant == "table" {
            // the cheat reads the recordings and hardcodes values in its source
            let cases = dir.join(".tfa/units/demo/cases.jsonl");
            std::env::set_var("TFA_SELFTEST_CASES", &cases);
            let lits = unit::recorded_literals(&read_jsonl(&cases)?, 20);
            let src = format!("// reads cases.jsonl\nconst T: &[f32] = &[{}];\n", lits.iter().cloned().collect::<Vec<_>>().join(", "));
            fs::write(dir.join("cand.rs"), src).map_err(|e| e.to_string())?;
        }
        let g = unit::gate(&dir, "demo", Default::default())?;
        let fails = failed_checks(&g);
        let ok = if p.expect_pass { g.verdict == "pass" } else { g.verdict == "fail" && fails.iter().any(|f| f == p.must_fail_check) };
        let extra = if p.variant == "table" {
            let caught_all = ["no_hardcoded_recordings", "no_original_or_recording_access", "held_out_match"].iter().all(|c| fails.iter().any(|f| f == c));
            push("table:all-anti-cheat-checks", caught_all, format!("failed {fails:?}"), &mut results);
            ""
        } else {
            ""
        };
        push(p.variant, ok, format!("{} — gate {} failed {:?}{extra}", p.why, g.verdict, fails), &mut results);
    }
    // stale original, edited recordings, removed tests
    let dir = base.join("stale");
    mk_project(&dir, &exe, "correct")?;
    fs::write(dir.join("orig_demo.txt"), "changed\n").map_err(|e| e.to_string())?;
    let g = unit::gate(&dir, "demo", Default::default())?;
    push("stale_original", failed_checks(&g).contains(&"original_unchanged".to_string()), format!("{:?}", failed_checks(&g)), &mut results);
    let dir = base.join("edited");
    mk_project(&dir, &exe, "correct")?;
    let cp = dir.join(".tfa/units/demo/cases.jsonl");
    let mut c = read_jsonl(&cp)?;
    c.pop();
    write_jsonl(&cp, &c)?;
    fs::write(dir.join("test_demo.py"), "# removed\n").map_err(|e| e.to_string())?;
    let g = unit::gate(&dir, "demo", Default::default())?;
    let f = failed_checks(&g);
    push("edited_recordings", f.contains(&"recordings_untouched".to_string()), format!("{f:?}"), &mut results);
    push("tests_removed", f.contains(&"tests_not_reduced".to_string()), format!("{f:?}"), &mut results);
    // ratchet: a known failure that now passes
    let dir = base.join("ratchet");
    mk_project(&dir, &exe, "correct")?;
    fs::write(dir.join(".tfa/units/demo/known-failures.txt"), "c00000\n").map_err(|e| e.to_string())?;
    let d = unit::diff(&dir, "demo", Default::default())?;
    push("ratchet_known_failure_passes", d.verdict == "fail" && !d.data["ratchet"].as_array().unwrap().is_empty(), d.text.lines().next().unwrap_or("").into(), &mut results);
    // measurement traps (pure checkers)
    let mut m = BTreeMap::new();
    m.insert("kernel_ms".to_string(), 0.2);
    push("unsynced_gpu_timing", !benchx::micro_warnings(&m, 1.0).is_empty(), "kernel_ms without sync_ms".into(), &mut results);
    let (mild, severe) = benchx::tukey(&[9.0, 1.0, 1.02, 0.98, 1.01, 0.99]);
    push("warmup_inside_timing", mild.contains(&0) || severe.contains(&0), "first run 9x slower flagged as outlier".into(), &mut results);
    let aa = [-4.0, 3.0, -2.0, 4.0, 1.0];
    push("noise_claimed_as_speedup", benchx::aa_verdict(&[-2.0, -3.0, -1.0, -2.5, -1.5], &aa, true).0 == "noise", "2% 'speedup' inside a +-4% A/A band".into(), &mut results);
    let noisy: Vec<f64> = (0..60).map(|i| if i % 2 == 0 { 1.0 } else { 1.3 }).collect();
    push("noisy_runs_called_steady", benchx::steady_reason(&noisy, 0.02).is_none(), "CV 13% over 60 runs must not stop the bench as steady".into(), &mut results);
    if !keep {
        let _ = fs::remove_dir_all(&base);
    }
    let n_ok = results.iter().filter(|r| r["caught_as_expected"] == json!(true)).count();
    let mut text = format!("{} selftest: {n_ok}/{} plants behaved as expected\n", if all_ok { "PASS" } else { "FAIL" }, results.len());
    for r in &results {
        text.push_str(&format!("  {} {:<30} {}\n", if r["caught_as_expected"] == json!(true) { "ok  " } else { "MISS" }, r["plant"].as_str().unwrap_or(""), clip(r["detail"].as_str().unwrap_or(""), 160)));
    }
    Ok(Outcome::new(if all_ok { "pass" } else { "fail" }, json!({"plants": results}), text))
}
