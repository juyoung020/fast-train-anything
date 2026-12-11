//! F3: `tfa train-eq` (L4). Native training is a fake process writing a CSV learning curve.
use std::path::PathBuf;
use tfa::native_cli::{Env, TrainEqArgs};
use tfa::result_types::{self as rt, TrainEq};
use tfa::train_eq::{final_metric, noninferior, parse_log};

const TRAIN: &str = r#"
import sys
a = sys.argv; g = lambda k: a[a.index(k) + 1]
seed, samples, log, level = int(g("--seed")), int(g("--samples")), g("--log-csv"), float(g("--level"))
with open(log, "w") as f:
    f.write("samples,wall_s,episodic_return\n")
    for i in range(1, 21):
        f.write("%d,%.3f,%.4f\n" % (samples * i // 20, 0.01 * i, level * i / 20 + 0.3 * ((seed * 7 + i) % 3 - 1)))
"#;

fn python() -> Option<String> {
    ["python", "python3"].into_iter().find(|p| std::process::Command::new(p).arg("--version").output().map(|o| o.status.success()).unwrap_or(false)).map(String::from)
}

fn project(name: &str, final_profile: bool) -> (PathBuf, Env) {
    let dir = std::env::temp_dir().join(format!("tfa_lane_f_eq_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("ref")).unwrap();
    std::fs::write(dir.join("train.py"), TRAIN).unwrap();
    // reference learning curves (one file per seed), ending near 100
    for s in 0..3 {
        let mut t = String::from("samples,wall_s,episodic_return\n");
        for i in 1..=20 {
            t += &format!("{},{},{}\n", 1000 * i, 0.5 * i as f64, 100.0 * i as f64 / 20.0 + (s as f64 - 1.0) * 0.5);
        }
        std::fs::write(dir.join(format!("ref/seed{s}.csv")), t).unwrap();
    }
    if final_profile {
        std::fs::create_dir_all(dir.join(".tfa/final/prof")).unwrap();
        std::fs::write(dir.join(".tfa/final/prof/summary.json"), "{}").unwrap();
    }
    (dir.clone(), Env { project: dir, root: None, json: false })
}

fn args(dir: &PathBuf, level: f64) -> TrainEqArgs {
    use clap::Parser;
    #[derive(Parser)]
    struct W {
        #[command(flatten)]
        a: TrainEqArgs,
    }
    let cmd = format!("{} \"{}\" --seed {{seed}} --samples {{samples}} --log-csv {{log}} --level {level}", python().unwrap(), dir.join("train.py").display());
    W::parse_from(["x", "--native-cmd", cmd.as_str(), "--reference-logs", "ref", "--samples", "20000"]).a
}

#[test]
fn reference_logs_csv_parsed() {
    // plain CSV with a metric column
    let r = parse_log("samples,wall_s,episodic_return\n10,0.5,1.0\n20,1.0,3.0\n", "episodic_return");
    assert_eq!(r.len(), 2);
    assert_eq!((r[1].samples, r[1].wall, r[1].value), (Some(20.0), Some(1.0), 3.0));
    // TensorBoard scalar export: absolute wall time, Step, Value
    let r = parse_log("Wall time,Step,Value\n1700000000.0,100,5.0\n1700000010.0,200,7.0\n", "episodic_return");
    assert_eq!(r.len(), 2);
    assert_eq!((r[1].wall, r[1].samples, r[1].value), (Some(10.0), Some(200.0), 7.0));
    // JSONL and plain text lines
    assert_eq!(parse_log("{\"episodic_return\": 4, \"step\": 1}\n{\"episodic_return\": 6}\n", "episodic_return").len(), 2);
    assert_eq!(parse_log("iter 1 episodic_return=12.5 loss=0.1\niter 2 episodic_return: 13\n", "episodic_return").iter().map(|r| r.value).collect::<Vec<_>>(), vec![12.5, 13.0]);
    // final metric = mean of the last 10 %
    let rows = parse_log(&(0..20).map(|i| format!("{{\"episodic_return\": {i}}}")).collect::<Vec<_>>().join("\n"), "episodic_return");
    assert_eq!(final_metric(&rows), Some(18.5));
    assert!(noninferior(&[96.0], &[100.0], 0.05) && !noninferior(&[94.0], &[100.0], 0.05));
}

#[test]
fn noninferior_pass_when_within_delta() {
    if python().is_none() {
        return;
    }
    let (dir, env) = project("pass", true);
    let o = tfa::train_eq::run(&env, &args(&dir, 97.0)).unwrap();
    assert_eq!(o.verdict, "pass", "{}", o.text);
    let r: TrainEq = rt::load(&dir.join(".tfa/train_eq.json")).unwrap();
    assert_eq!(r.noninferior, Some(true));
    assert_eq!((r.same_samples.native.len(), r.same_samples.reference.len()), (3, 3));
    assert!(r.same_wallclock.is_some(), "reference wall times come from the logs");
    assert!(o.text.lines().count() <= 10);
}

#[test]
fn noninferior_fail_when_worse() {
    if python().is_none() {
        return;
    }
    let (dir, env) = project("fail", true);
    let o = tfa::train_eq::run(&env, &args(&dir, 80.0)).unwrap();
    assert_eq!(o.verdict, "fail", "{}", o.text);
    let r: TrainEq = rt::load(&dir.join(".tfa/train_eq.json")).unwrap();
    assert_eq!((r.verdict.as_str(), r.noninferior), ("fail", Some(false)));
}

#[test]
fn waits_for_final_profile() {
    if python().is_none() {
        return;
    }
    let (dir, env) = project("wait", false);
    let o = tfa::train_eq::run(&env, &args(&dir, 97.0)).unwrap();
    assert!(o.text.contains("pending"), "{}", o.text);
    let r: TrainEq = rt::load(&dir.join(".tfa/train_eq.json")).unwrap();
    assert_eq!(r.verdict, "pending");
    assert!(!dir.join(".tfa/train_eq").exists(), "nothing may run before the end measurement");
}
