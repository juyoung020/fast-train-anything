use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use tfa::hook::pre_tool_use;

fn project(name: &str) -> (PathBuf, PathBuf) {
    let base = std::env::temp_dir().join(format!("tfa-hook-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let p = base.join("proj");
    for d in [".tfa/baseline/heldout", ".tfa/wt/sim/sim/kernels", "native/sim/kernels", "native/fta-core/src"] {
        std::fs::create_dir_all(p.join(d)).unwrap();
    }
    let r = base.join("reference");
    std::fs::create_dir_all(&r).unwrap();
    (p, r)
}

fn call(cwd: &Path, tool: &str, input: Value) -> Value {
    json!({"hook_event_name": "PreToolUse", "cwd": cwd.to_string_lossy(), "tool_name": tool, "tool_input": input})
}

#[test]
fn blocks_reference_edit() {
    let (p, r) = project("refedit");
    let f = r.join("train.py");
    for role in ["planner", "worker", ""] {
        let why = pre_tool_use(&call(&p, "Edit", json!({"file_path": f.to_string_lossy()})), role, Some(&r));
        assert!(why.unwrap().contains("reference"));
    }
    assert!(pre_tool_use(&call(&p, "Write", json!({"file_path": ".tfa/baseline/spec.yaml"})), "planner", Some(&r)).is_none());
    assert!(pre_tool_use(&call(&p, "Write", json!({"file_path": ".tfa/baseline/spec.d/aero.yaml"})), "planner", Some(&r)).is_none());
    assert!(pre_tool_use(&call(&p, "Write", json!({"file_path": ".tfa/baseline/spec.yaml"})), "worker", Some(&r)).is_some());
    assert!(pre_tool_use(&call(&p, "Write", json!({"file_path": ".tfa/baseline/truth/seed0.safetensors"})), "planner", Some(&r)).is_some());
    assert!(pre_tool_use(&call(&p, "Bash", json!({"command": format!("echo x > \"{}\"", f.display())})), "planner", Some(&r)).is_some());
    assert!(pre_tool_use(&call(&p, "Bash", json!({"command": "rm -rf .tfa/baseline/truth"})), "", Some(&r)).is_some());
}

#[test]
fn blocks_status_edit() {
    let (p, r) = project("status");
    assert!(pre_tool_use(&call(&p, "Write", json!({"file_path": "native/status.json"})), "worker", Some(&r)).unwrap().contains("tfa verify"));
    let wt = p.join(".tfa/wt/sim");
    assert!(pre_tool_use(&call(&wt, "Bash", json!({"command": "cp /tmp/x.json native/status.json"})), "worker", Some(&r)).is_some());
    assert!(pre_tool_use(&call(&p, "Edit", json!({"file_path": "native/fta-core/src/tile.rs"})), "repair", Some(&r)).unwrap().contains("fta-core"));
    assert!(pre_tool_use(&call(&p, "Edit", json!({"file_path": "native/sim/src/contract_gen.rs"})), "worker", Some(&r)).unwrap().contains("tfa native new"));
    assert!(pre_tool_use(&call(&p, "Write", json!({"file_path": "native/run"})), "worker", Some(&r)).is_some());
}

#[test]
fn blocks_worker_reading_reference() {
    let (p, r) = project("wread");
    let wt = p.join(".tfa/wt/sim");
    let f = r.join("train.py").to_string_lossy().to_string();
    assert!(pre_tool_use(&call(&wt, "Read", json!({"file_path": f})), "worker", Some(&r)).is_some());
    assert!(pre_tool_use(&call(&wt, "Grep", json!({"pattern": "def step", "path": r.to_string_lossy()})), "repair", Some(&r)).is_some());
    assert!(pre_tool_use(&call(&p, "Glob", json!({"pattern": ".tfa/baseline/heldout/*"})), "worker", Some(&r)).is_some());
    assert!(pre_tool_use(&call(&wt, "Bash", json!({"command": format!("cat {f}")})), "worker", Some(&r)).is_some());
    assert!(pre_tool_use(&call(&wt, "Bash", json!({"command": "cat $FTA_REFERENCE_ROOT/train.py"})), "worker", Some(&r)).is_some());
}

#[test]
fn planner_not_blocked_reading_reference() {
    let (p, r) = project("planner");
    let f = r.join("train.py").to_string_lossy().to_string();
    assert!(pre_tool_use(&call(&p, "Read", json!({"file_path": f})), "planner", Some(&r)).is_none());
    assert!(pre_tool_use(&call(&p, "Bash", json!({"command": format!("cat {f}")})), "planner", Some(&r)).is_none());
    assert!(pre_tool_use(&call(&p, "Edit", json!({"file_path": "native/contract.yaml"})), "planner", Some(&r)).is_none());
    let outside = PathBuf::from(format!("/tfa-hook-no-project-{}/x", std::process::id()));
    assert!(tfa::hook::project_of(&outside).is_none());
    assert!(pre_tool_use(&call(&outside, "Edit", json!({"file_path": "native/status.json"})), "worker", Some(&r)).is_none());
}

#[test]
fn allows_slot_edit() {
    let (p, r) = project("slot");
    let wt = p.join(".tfa/wt/sim");
    assert!(pre_tool_use(&call(&wt, "Edit", json!({"file_path": "sim/kernels/sim_step.cu"})), "worker", Some(&r)).is_none());
    assert!(pre_tool_use(&call(&p, "Write", json!({"file_path": "native/sim/kernels/sim_step.cu"})), "worker", Some(&r)).is_none());
    assert!(pre_tool_use(&call(&wt, "Bash", json!({"command": "cargo build 2>&1 | tail -5 > build.log"})), "worker", Some(&r)).is_none());
    assert!(pre_tool_use(&call(&wt, "Read", json!({"file_path": "sim/kernels/sim_step.cu"})), "worker", Some(&r)).is_none());
}

fn stop_hook(p: &Path, role: &str, build: &str, verify: &str) -> (i32, String) {
    let mut c = Command::new(env!("CARGO_BIN_EXE_tfa"))
        .args(["hook", "stop"])
        .env("FTA_ROLE", role)
        .env("FTA_MODULE", "sim")
        .env("FTA_HOOK_BUILD", build)
        .env("FTA_HOOK_VERIFY", verify)
        .current_dir(p)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    c.stdin.take().unwrap().write_all(json!({"hook_event_name": "Stop", "cwd": p.to_string_lossy()}).to_string().as_bytes()).unwrap();
    let o = c.wait_with_output().unwrap();
    (o.status.code().unwrap(), String::from_utf8_lossy(&o.stdout).to_string())
}

#[test]
fn stop_blocks_on_failing_l1() {
    let (p, _) = project("stopfail");
    let fail = "echo FAIL L1 sim.sim_step  buffer=state env=5&& echo owner: native/sim/kernels/sim_step.cu&& echo hint: only env 5 differs&& echo extra&& exit 1";
    let fail = if cfg!(windows) { fail.to_string() } else { fail.replace("&&", " &&") };
    let (code, out) = stop_hook(&p, "repair", "echo ok", &fail);
    assert_eq!(code, 0);
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["decision"], "block");
    let reason = v["reason"].as_str().unwrap();
    assert!(reason.starts_with("FAIL L1 sim.sim_step") && reason.lines().count() == 4, "{reason}");
    let (_, out) = stop_hook(&p, "repair", "echo error[E0308]: mismatched types&& exit 1", "echo ok");
    assert!(out.contains("BUILD FAIL"));
}

#[test]
fn stop_passes_when_l1_green() {
    let (p, _) = project("stopok");
    let (code, out) = stop_hook(&p, "repair", "echo ok", "echo PASS L1 sim");
    assert_eq!((code, out.trim()), (0, ""));
    for role in ["worker", "planner"] {
        let (code, out) = stop_hook(&p, role, "exit 1", "exit 1");
        assert_eq!((code, out.trim()), (0, ""), "{role}");
    }
}

#[test]
fn stop_is_bounded_without_progress() {
    let (p, _) = project("stopbound");
    let fail = if cfg!(windows) { "echo FAIL L1 sim.sim_step env=5&& exit 1" } else { "echo FAIL L1 sim.sim_step env=5 && exit 1" };
    for i in 1..=5 {
        let (_, out) = stop_hook(&p, "repair", "echo ok", fail);
        assert!(out.contains("block") && out.contains(&format!("{i}/5")), "{i}: {out}");
    }
    let (code, out) = stop_hook(&p, "repair", "echo ok", fail);
    assert_eq!((code, out.trim()), (0, ""));
    let stuck: Value = serde_json::from_str(&std::fs::read_to_string(p.join(".tfa/stuck/sim.json")).unwrap()).unwrap();
    assert!(stuck["failure"].as_str().unwrap().contains("FAIL L1 sim.sim_step"));
    let (_, out) = stop_hook(&p, "repair", "echo ok", if cfg!(windows) { "echo FAIL L1 sim.reset_done&& exit 1" } else { "echo FAIL L1 sim.reset_done && exit 1" });
    assert!(out.contains("1/5"));
    stop_hook(&p, "repair", "echo ok", "echo PASS");
    assert!(!p.join(".tfa/stuck/sim.json").exists());
}

#[test]
fn extra_reference_roots_block_worker_reads() {
    let (p, r) = project("xroots");
    let other = r.parent().unwrap().join("other_impl");
    std::fs::create_dir_all(&other).unwrap();
    std::fs::write(p.join(".tfa/reference_roots.txt"), format!("# outside the project\n{}\n", other.display())).unwrap();
    let wt = p.join(".tfa/wt/sim");
    let run = |role: &str, file: &Path| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_tfa"))
            .args(["hook", "pre-tool-use"])
            .env("FTA_ROLE", role)
            .env_remove("FTA_REFERENCE_ROOT")
            .current_dir(&wt)
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        c.stdin.take().unwrap().write_all(call(&wt, "Read", json!({"file_path": file.to_string_lossy()})).to_string().as_bytes()).unwrap();
        c.wait_with_output().unwrap().status.code().unwrap()
    };
    assert_eq!(run("worker", &other.join("kernel.cu")), 2);
    assert_eq!(run("planner", &other.join("kernel.cu")), 0);
    assert_eq!(run("worker", &p.join(".tfa/baseline/spec.yaml")), 0);
}

#[test]
fn agents_do_not_measure() {
    let (p, r) = project("prof");
    for role in ["planner", "worker", "repair"] {
        assert!(pre_tool_use(&call(&p, "Read", json!({"file_path": ".tfa/final/prof/session.json"})), role, Some(&r)).is_some());
        assert!(pre_tool_use(&call(&p, "Read", json!({"file_path": ".tfa/baseline/prof/summary.json"})), role, Some(&r)).is_none());
        assert!(pre_tool_use(&call(&p, "Bash", json!({"command": "fta-prof run --mode deep -- native/run"})), role, Some(&r)).is_some());
        assert!(pre_tool_use(&call(&p, "Bash", json!({"command": "cat .tfa/final/prof/trace.json | head"})), role, Some(&r)).is_some());
    }
    assert!(pre_tool_use(&call(&p, "Bash", json!({"command": "cargo build --release"})), "worker", Some(&r)).is_none());
}

#[test]
fn stop_blocks_comments_in_code() {
    let (p, _) = project("stopcomments");
    std::fs::write(p.join("x.cu"), "__global__ void k() {} // why\n").unwrap();
    let (_, out) = stop_hook(&p, "worker", "exit 1", "exit 1");
    assert!(out.contains("COMMENTS") && out.contains("SPEC.md"), "{out}");
    std::fs::write(p.join("x.cu"), "__global__ void k() {}\n").unwrap();
    let (code, out) = stop_hook(&p, "worker", "exit 1", "exit 1");
    assert_eq!((code, out.trim()), (0, ""));
}

#[test]
fn blocks_agents_reading_answer_keys() {
    let (p, r) = project("answers");
    let key = "C:/plugin/harness/tests/fixtures/cartpole_ppo/contract.yaml";
    for role in ["planner", "worker", "repair"] {
        assert!(pre_tool_use(&call(&p, "Read", json!({"file_path": key})), role, Some(&r)).unwrap().contains("answer keys"));
        assert!(pre_tool_use(&call(&p, "Bash", json!({"command": format!("cat {key}")})), role, Some(&r)).is_some());
    }
    assert!(pre_tool_use(&call(&p, "Read", json!({"file_path": "C:/plugin/skills/training-fast-anything/contract.md"})), "planner", Some(&r)).is_none());
}

#[test]
fn agents_use_the_measurement_tools_and_core_parts() {
    let (p, r) = project("selfmeasure");
    let f = p.join("native/sim/kernels/sim_step.cu");
    let edit = |text: &str, role: &str| pre_tool_use(&call(&p, "Write", json!({"file_path": f.to_string_lossy(), "content": text})), role, Some(&r));
    assert!(edit("cudaEvent_t a; cudaEventRecord(a);", "worker").unwrap().contains(".tfa/gap.json"));
    assert!(edit("long long t0 = clock64();", "repair").unwrap().contains("phases:"));
    assert!(edit("uint32_t m = 0xD2511F53u;", "worker").unwrap().contains("philox"));
    assert!(edit("for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);", "worker").unwrap().contains("warp_reduce"));
    assert!(edit("float y = __shfl_sync(0xffffffffu, x, 0);", "worker").is_none());
    assert!(edit("cudaEventRecord(a);", "").is_none());
    let step = p.join("spec/steps/09_t.py");
    let why = pre_tool_use(&call(&p, "Write", json!({"file_path": step.to_string_lossy(), "content": "import time\nt = time.perf_counter()"})), "planner", Some(&r));
    assert!(why.unwrap().contains("hand-made timing"));
    let bash = |cmd: &str| pre_tool_use(&call(&p, "Bash", json!({"command": cmd})), "planner", Some(&r));
    assert!(bash("nvcc -Xptxas -v native/sim/kernels/sim_step.cu").unwrap().contains("tfa native resources"));
    assert!(bash("cuobjdump --dump-resource-usage a.exe").unwrap().contains("resources.json"));
    assert!(bash("tfa native resources").is_none());
}

#[test]
fn measurement_blocks_have_no_side_doors() {
    let (p, r) = project("sidedoors");
    let f = p.join("native/sim/kernels/sim_step.cu");
    let multi = pre_tool_use(&call(&p, "MultiEdit", json!({"file_path": f.to_string_lossy(), "edits": [{"old_string": "a", "new_string": "cudaEventRecord(e);"}]})), "worker", Some(&r));
    assert!(multi.unwrap().contains("hand-made timing"));
    let split = pre_tool_use(&call(&p, "Write", json!({"file_path": f.to_string_lossy(), "content": "for (int o = 16; o > 0; o >>= 1) {\n  float t = __shfl_xor_sync(0xffffffffu, v, o);\n  v = v + t;\n}"})), "worker", Some(&r));
    assert!(split.unwrap().contains("warp_reduce"));
    let bash = |cmd: &str| pre_tool_use(&call(&p, "Bash", json!({"command": cmd})), "worker", Some(&r));
    assert!(bash("cat > native/sim/kernels/t.cu <<'EOF'\ncudaEventRecord(a);\nEOF").unwrap().contains("hand-made timing"));
    assert!(bash("ptxas -v x.ptx").unwrap().contains("tfa native resources"));
    let spec = pre_tool_use(&call(&p, "Write", json!({"file_path": p.join("SPEC.md").to_string_lossy(), "content": "Timing comes from the harness, never std::chrono in the program."})), "planner", Some(&r));
    assert!(spec.is_none(), "{spec:?}");
}
