use serde_json::Value as J;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tfa::native_cli::{Env, GoNativeArgs};

static SERIAL: Mutex<()> = Mutex::new(());

const FAKE_PROF: &str = r#"
import json, os, sys
a = sys.argv; out = a[a.index('--out') + 1]
os.makedirs(out, exist_ok=True)
json.dump({'steps': {}, 'measurement': {'confidence': 'ok', 'stop': 'exit'}, 'findings': [], 'sol_table': [], 'gpu_other_processes': []}, open(os.path.join(out, 'summary.json'), 'w'))
open(os.path.join(out, 'report.md'), 'w').write('# fta-prof report\n- hot: app work 90%\n')
print(json.dumps({'verdict': 'pass'}))
"#;

fn w(p: &Path, s: &str) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, s).unwrap();
}

fn git(dir: &Path, args: &[&str]) -> String {
    let o = std::process::Command::new("git").args(["-c", "user.name=t", "-c", "user.email=t@t"]).args(args).current_dir(dir).output().unwrap();
    assert!(o.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&o.stderr));
    String::from_utf8_lossy(&o.stdout).trim().to_string()
}

struct P {
    dir: PathBuf,
    stub: PathBuf,
}

fn entry() -> &'static str {
    if cfg!(windows) { "app.cmd" } else { "sh app.sh" }
}

fn project(name: &str) -> P {
    let base = std::env::temp_dir().join(format!("tfa_inplace_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let dir = base.join("proj");
    let stub = base.join("stub");
    w(&dir.join("app.cmd"), "@type answer.txt\r\n");
    w(&dir.join("app.sh"), "cat answer.txt\n");
    w(&dir.join("answer.txt"), "42\n");
    git(&dir, &["init", "-q", "-b", "master"]);
    git(&dir, &["add", "-A"]);
    git(&dir, &["commit", "-q", "-m", "reference"]);
    w(&base.join("tools/fake_prof.py"), FAKE_PROF);
    std::env::set_var("FTA_PROF", base.join("tools/fake_prof.py"));
    for v in ["FTA_FLOW_RUN", "FTA_FLOW_BUILD", "FTA_FLOW_LAYERS", "FTA_GPU_LOCK"] {
        std::env::remove_var(v);
    }
    P { dir, stub }
}

impl P {
    fn go(&self, repairs: usize) -> (tfa::util::Outcome, J) {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let env = Env { project: self.dir.clone(), root: Some(root), json: false };
        let a = GoNativeArgs { entry: Some(entry().into()), cpu: true, agents: format!("stub:{}", self.stub.display()), max_parallel: 1, max_repairs: repairs, external_oracle: None, speed_repairs: Some(repairs) };
        let o = tfa::agent_native::run(&env, &a).unwrap();
        let flow: J = serde_json::from_str(&std::fs::read_to_string(self.dir.join(".tfa/flow.json")).unwrap()).unwrap();
        (o, flow)
    }
}

fn events<'a>(flow: &'a J, key: &str) -> Vec<&'a J> {
    flow["events"].as_array().unwrap().iter().filter_map(|e| e.get(key)).collect()
}

#[test]
fn native_reference_runs_the_repair_loop_on_its_own_code() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = project("loop");
    w(&p.stub.join("repair/program/NOTES.md"), "tried a faster path\n");
    let (o, flow) = p.go(1);
    let prog: J = serde_json::from_str(&std::fs::read_to_string(p.dir.join(".tfa/baseline/program.json")).unwrap()).unwrap();
    assert_eq!(prog["dir"], ".", "{prog}");
    assert_eq!(prog["check"]["output"], ".tfa/baseline/output.txt");
    assert_eq!(git(&p.dir, &["rev-parse", "--abbrev-ref", "HEAD"]), "tfa");
    assert_eq!(git(&p.dir, &["rev-list", "--count", "master"]), "1", "the user's branch is untouched");
    let stages: Vec<&J> = events(&flow, "stage");
    assert!(!stages.iter().any(|s| ["plan", "generate", "fill"].contains(&s.as_str().unwrap())), "no design stages: {stages:?}\n{}", o.text);
    let kinds: Vec<&str> = flow["measurements"].as_array().unwrap().iter().filter_map(|m| m["kind"].as_str()).collect();
    assert_eq!(kinds.first(), Some(&"baseline"), "{flow}");
    assert!(kinds.contains(&"final"), "{flow}");
    let repaired: Vec<&str> = flow["agents"].as_array().unwrap().iter().filter(|a| a["role"] == "repair").filter_map(|a| a["key"].as_str()).collect();
    assert!(!repaired.is_empty() && repaired.iter().all(|k| *k == "program"), "{flow}");
    assert!(events(&flow, "check").iter().all(|c| *c == "pass"), "{flow}");
    let prompt = std::fs::read_dir(p.dir.join(".tfa/agents")).unwrap().flatten().find(|e| e.file_name().to_string_lossy().contains("_repair_program")).unwrap();
    let text = std::fs::read_to_string(prompt.path()).unwrap();
    assert!(text.contains("the whole reference program") && text.contains("hot: app work 90%"), "{text}");
}

#[test]
fn a_change_that_alters_the_output_fails_the_check() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = project("wrong");
    w(&p.stub.join("repair/program/answer.txt"), "41\n");
    let (_, flow) = p.go(1);
    let fails: Vec<&J> = events(&flow, "check").into_iter().filter(|c| *c == "fail").collect();
    assert!(!fails.is_empty(), "{flow}");
    assert_eq!(std::fs::read_to_string(p.dir.join("answer.txt")).unwrap().trim(), "42", "the kept program is the verified one");
}
