use crate::audit_types::Audit;
use crate::judge::Decision;
use crate::native_cli::{paths, BisectArgs, CardAuditArgs, ContractCheckArgs, Env, GoNativeArgs, NativeLintArgs, NativeNewArgs, NativeReportArgs, SolArgs, SpecAskArgs, TrainEqArgs, VerifyArgs, BaselineArgs};
use crate::result_types::{load, save, Speed};
use crate::status_types::Status;
use crate::util::Outcome;
use crate::util::{read_jsonl, shell_split, Res};
use serde_json::{json, Value as J};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

fn parse<T: clap::Args>(argv: &[&str]) -> T {
    use clap::Parser;
    #[derive(Parser)]
    struct W<T: clap::Args> {
        #[command(flatten)]
        a: T,
    }
    W::<T>::parse_from(std::iter::once("tfa").chain(argv.iter().copied())).a
}

#[derive(Debug, Clone)]
struct Job {
    role: &'static str,
    key: String,
    cwd: PathBuf,
    prompt: String,
    round: usize,
}

#[derive(Debug, Clone)]
struct Launch {
    settings: Option<PathBuf>,
    refs: String,
    root: PathBuf,
    project: PathBuf,
    archs: Option<String>,
}


pub const UNAVAILABLE: [&str; 5] = ["Claude AI usage limit reached", "You've hit your", "Invalid API key", "Credit balance is too low", "cannot start claude"];

pub fn unavailable(log: &str, is_error: bool) -> Option<String> {
    let first = log.trim_start().lines().next().unwrap_or("");
    let hit = UNAVAILABLE.iter().any(|u| first.starts_with(u) || is_error && log.contains(u));
    hit.then(|| crate::util::clip(log.trim(), 400))
}

struct Flow<'a> {
    env: &'a Env,
    a: &'a GoNativeArgs,
    root: PathBuf,
    state: J,
    stub: Option<PathBuf>,
    noisy: bool,
    prog: crate::program::Program,
}

fn exe_name(n: &str) -> String {
    if cfg!(windows) { format!("{n}.exe") } else { n.into() }
}

fn git(dir: &Path, args: &[&str]) -> Res<String> {
    let o = Command::new("git").args(args).current_dir(dir).output().map_err(|e| format!("git: {e}"))?;
    if !o.status.success() {
        return Err(format!("git {} in {}: {}", args.join(" "), dir.display(), String::from_utf8_lossy(&o.stderr).trim()));
    }
    Ok(String::from_utf8_lossy(&o.stdout).trim().to_string())
}

pub fn end_checks(env: &Env) -> Vec<(&'static str, Res<Outcome>)> {
    let job = env.path(std::path::Path::new(crate::determinism::JOB_DIR));
    vec![
        ("determinism", Ok(crate::determinism::from_job(&job))),
        ("graph-check", crate::graphcheck::run(env, &parse::<crate::graphcheck::GraphCheckArgs>(&["--from", crate::determinism::JOB_DIR]))),
        ("mem-audit", crate::memaudit::run(env, &parse::<crate::memaudit::MemAuditArgs>(&[]))),
    ]
}

fn copy_into(from: &Path, to: &Path) -> Res<usize> {
    let mut n = 0;
    for e in std::fs::read_dir(from).map_err(|e| format!("{}: {e}", from.display()))? {
        let e = e.map_err(|e| e.to_string())?;
        let name = e.file_name().to_string_lossy().to_string();
        if name == "ASK" || name == "ANSWER" || (name.starts_with('r') && name[1..].parse::<usize>().is_ok() && e.path().is_dir()) {
            continue;
        }
        let dst = to.join(&name);
        if e.path().is_dir() {
            std::fs::create_dir_all(&dst).map_err(|e| e.to_string())?;
            n += copy_into(&e.path(), &dst)?;
        } else {
            if let Some(d) = dst.parent() {
                std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
            }
            std::fs::copy(e.path(), &dst).map_err(|er| format!("{} -> {}: {er}", e.path().display(), dst.display()))?;
            n += 1;
        }
    }
    Ok(n)
}

impl<'a> Flow<'a> {
    fn p(&self, s: &str) -> PathBuf {
        self.env.path(s)
    }
    fn abs(&self, s: &str) -> PathBuf {
        std::path::absolute(self.p(s)).unwrap_or(self.p(s))
    }
    fn native(&self) -> PathBuf {
        self.p(&self.prog.dir)
    }
    fn save(&self) -> Res {
        crate::util::write_json(&self.p(paths::FLOW), &self.state)
    }
    fn stage(&mut self, s: &str) -> Res {
        self.state["stage"] = json!(s);
        self.event(json!({"stage": s}));
        self.save()
    }
    fn event(&mut self, e: J) {
        let mut e = e;
        e["t"] = json!(crate::util::now());
        self.state["events"].as_array_mut().unwrap().push(e);
    }
    fn status(&self) -> Option<Status> {
        Status::load(&self.p(&self.prog.status)).ok()
    }
    fn contract(&self) -> Res<crate::contract_types::Contract> {
        crate::contract_types::Contract::load(&self.p(paths::CONTRACT))
    }
    fn slot_modules(&self) -> Vec<String> {
        self.prog.modules().unwrap_or_else(|| self.contract().map(|c| crate::codegen::slot_modules(&c)).unwrap_or_default())
    }

    fn run_cmd(&self) -> String {
        if let Ok(r) = std::env::var("FTA_FLOW_RUN") {
            if !r.trim().is_empty() {
                return r;
            }
        }
        if !self.prog.run.is_empty() {
            return self.prog.run.clone();
        }
        let exe = self.native().join("target").join("release").join(exe_name("fta-app"));
        if exe.exists() {
            return format!("\"{}\"", exe.display());
        }
        format!("\"{}\"", self.native().join(if cfg!(windows) { "run.cmd" } else { "run" }).display())
    }

    fn reference_roots(&self) -> String {
        if self.prog.in_place() {
            return String::new();
        }
        let mut v = vec![];
        if let Ok(rd) = std::fs::read_dir(&self.env.project) {
            for e in rd.flatten() {
                let n = e.file_name().to_string_lossy().to_string();
                if [".tfa", "native", ".git", paths::SPEC_DOC, "spec"].contains(&n.as_str()) {
                    continue;
                }
                v.push(std::path::absolute(e.path()).unwrap_or(e.path()));
            }
        }
        std::env::join_paths(v).map(|s| s.to_string_lossy().to_string()).unwrap_or_default()
    }

    fn settings(&self) -> Res<PathBuf> {
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let cmd = |ev: &str| format!("\"{}\" hook {ev}", exe.display());
        let s = json!({"hooks": {
            "PreToolUse": [{"matcher": "Edit|Write|MultiEdit|NotebookEdit|Read|Grep|Glob|Bash", "hooks": [{"type": "command", "command": cmd("pre-tool-use"), "timeout": 10}]}],
            "Stop": [{"hooks": [{"type": "command", "command": cmd("stop"), "timeout": 1800}]}],
            "SubagentStop": [{"hooks": [{"type": "command", "command": cmd("stop"), "timeout": 1800}]}]
        }});
        let p = std::path::absolute(self.p(".tfa/agents/settings.json")).map_err(|e| e.to_string())?;
        crate::util::write_json(&p, &s)?;
        Ok(p)
    }

    fn brief(&self, role: &str) -> PathBuf {
        self.root.join("skills/training-fast-anything/agents").join(format!("{role}.md"))
    }

    fn prompt(&self, role: &str, module: Option<&str>, task: &str) -> String {
        let project = std::path::absolute(&self.env.project).unwrap_or(self.env.project.clone());
        let mut s = gpu_basics(&self.root);
        s += &format!(
            "You are the {role} of a training-fast-anything native rebuild (no human in the loop: never ask questions, decide).\n\
             Read your brief first: {}\nAlso: {}, {} and {}.\n\
             Project (holds .tfa/ and native/): {}\nPlugin root (ontology, fta-core, skills): {}\n\
             `tfa` is on PATH. Paths in the brief like `../spec.md` are relative to the brief.\n",
            self.brief(role).display(),
            self.root.join("skills/training-fast-anything/interfaces.md").display(),
            self.root.join("skills/training-fast-anything/contract.md").display(),
            self.root.join("skills/training-fast-anything/contract-shape.md").display(),
            project.display(),
            self.root.display()
        );
        s.push_str("The code you write and its measured numbers appear in the run report under your role and module, and the report is shown to the user at the end of the run.\n");
        if let (true, Some(m)) = (self.prog.in_place(), module) {
            let w = std::path::absolute(self.wt(m)).unwrap_or(self.wt(m));
            let check = match &self.prog.check {
                crate::program::Check::Oracle(c) => format!("`{c}` exits 0"),
                _ => format!("the standard output of `{}` equals {} byte for byte", self.prog.run, project.join(crate::program::OUTPUT).display()),
            };
            s.push_str(&format!("Your module: {m}, the whole reference program, kept in place and changed by you. Work only in your current directory {} (a git worktree of the reference); change any of its files.
                Build with `{}` there, run `{}` there; the result must stay the same: {check}. Time it with three runs of that command and keep the fastest; measure after every change and keep going while it gets faster. GPU runs serialize themselves.                 Before you finish, add your round to SPEC.md ## Rounds ({}): what you changed and what you tried and dropped; read the earlier entries first, build on kept rounds and do not retake a direction a reverted round took.\n",
                w.display(), if self.prog.build.is_empty() { "nothing (no build step)" } else { &self.prog.build }, self.prog.run, project.join(paths::SPEC_DOC).display()));
        } else if let Some(m) = module {
            if role != "repair" {
                s.push_str(&format!("Your module: {m}. Work only in your current directory (your worktree of the native repo); edit only files your module owns.\n\
                    Design once: write every slot from the spec, the recorded truth and the bounds; the harness builds and checks L1, verifies and measures.\n"));
            } else {
                s.push_str(&format!("Your module: {m}. Work only in your current directory (your worktree of the native repo); edit only files your module owns.\n\
                Check yourself with exactly this command: tfa --project \"{}\" verify --layers L1 --fast --module {m} --run \"{w}/{}\" --in-dir \"{w}/verify_in\" --out-dir \"{w}/verify_out\" --status \"{w}/status.json\" --out \"{w}/verify.json\" (all paths absolute, because tfa resolves relative paths against the project, not this dir). Time a kernel of your build with exactly: tfa --project \"{}\" kbench <kernel> --run \"{w}/{}\" --in-dir \"{w}/kbench_in\" --out \"{w}/kbench.json\"; see its registers, spills, stack and shared memory with: tfa --project \"{}\" native resources --dir \"{w}\"; measure after every change and keep going while it gets faster. GPU runs serialize themselves. Before you finish, add your round to SPEC.md ## Rounds ({}): what you changed and what you tried and dropped, each speed result as a `- [claim S-<n>]` with a step under spec/steps/ that re-times it with kbench (tfa spec check runs every step when you stop); read the earlier entries first, build on kept rounds and do not retake a direction a reverted round took.\n",
                project.display(), if cfg!(windows) { "run.cmd" } else { "run" }, project.display(), if cfg!(windows) { "run.cmd" } else { "run" }, project.display(), project.join(paths::SPEC_DOC).display(), w = std::path::absolute(self.wt(m)).unwrap_or(self.wt(m)).display()));
            }
        }
        s.push_str(&measured_context(&self.env.project));
        if role != "repair" {
            s.push_str(&kernel_context(&self.env.project));
        }
        s.push_str("\n## Task\n");
        s.push_str(task);
        s
    }

    fn launch(&self) -> Res<Launch> {
        let live = self.stub.is_none();
        let sol: J = load(&self.p(paths::SOL)).unwrap_or(J::Null);
        Ok(Launch {
            settings: if live { Some(self.settings()?) } else { None },
            refs: self.reference_roots(),
            root: self.root.clone(),
            project: std::path::absolute(&self.env.project).unwrap_or(self.env.project.clone()),
            archs: sol["device"]["sm"].as_u64().filter(|s| *s > 0).map(|s| format!("sm_{s}")),
        })
    }

    fn dispatch(&mut self, jobs: Vec<Job>) -> Res<Vec<J>> {
        if jobs.is_empty() || !self.state["agents_unavailable"].is_null() {
            return Ok(vec![]);
        }
        let l = self.launch()?;
        let par = self.a.max_parallel.max(1);
        let mut results = vec![];
        for chunk in jobs.chunks(par) {
            let mut handles = vec![];
            for j in chunk.iter().cloned() {
                let seq = self.state["agent_seq"].as_u64().unwrap_or(0) + 1;
                self.state["agent_seq"] = json!(seq);
                let pf = self.p(&format!(".tfa/agents/{seq:04}_{}_{}.prompt.md", j.role, j.key));
                let _ = std::fs::create_dir_all(pf.parent().unwrap());
                let _ = std::fs::write(&pf, &j.prompt);
                let stub = self.stub.clone();
                let l = l.clone();
                handles.push(std::thread::spawn(move || run_agent(&j, seq, stub.as_deref(), &l)));
            }
            for h in handles {
                let r = h.join().map_err(|_| "agent thread panicked".to_string())?;
                results.push(r);
            }
        }
        for r in &results {
            if let Some(u) = r["unavailable"].as_str() {
                self.state["agents_unavailable"] = json!(u);
            }
        }
        for r in &results {
            self.event(json!({"agent": r}));
            self.state["agents"].as_array_mut().unwrap().push(r.clone());
        }
        self.save()?;
        Ok(results)
    }

    fn baseline(&mut self) -> Res<Option<Outcome>> {
        self.stage("baseline")?;
        let b = self.p(paths::BASELINE);
        let complete = self.p(paths::SPEED).exists() && (self.p(crate::program::PROGRAM).exists() || [paths::SPEC, paths::HORIZON].iter().all(|f| self.p(f).exists()) && b.join("truth").join("DONE").exists());
        if complete {
            let s: Speed = load(&self.p(paths::SPEED))?;
            self.state["measurements"].as_array_mut().unwrap().push(json!({"kind": "baseline", "reused": true, "env_steps_per_s": s.env_steps_per_s, "step_us": s.step_median_us, "prof": paths::BASELINE_PROF}));
            return Ok(None);
        }
        let entry = self.a.entry.clone().or_else(|| self.state["entry"].as_str().map(String::from));
        let Some(entry) = entry else {
            return Ok(Some(Outcome::fail("no baseline and no --entry", "tfa go --entry \"python train.py ...\"")));
        };
        self.state["entry"] = json!(entry);
        let mut ba: BaselineArgs = parse(&["--entry", &entry]);
        ba.entry = entry.clone();
        ba.external_oracle = self.a.external_oracle.clone();
        let o = {
            let _g = crate::util::gpu_lock();
            crate::baseline::run(self.env, &ba)?
        };
        let s: Option<Speed> = load(&self.p(paths::SPEED)).ok();
        self.state["measurements"].as_array_mut().unwrap().push(json!({"kind": "baseline", "reused": false, "env_steps_per_s": s.as_ref().map(|s| s.env_steps_per_s), "step_us": s.as_ref().map(|s| s.step_median_us), "prof": paths::BASELINE_PROF}));
        if o.verdict != "pass" {
            return Ok(Some(o));
        }
        self.prog = crate::program::Program::load(&self.env.project);
        Ok(None)
    }

    fn kernel_rules(&self) -> String {
        std::fs::read_to_string(self.root.join("skills/training-fast-anything/domains/kernels.md"))
            .map(|t| format!("\n\nKernel rules (skills/training-fast-anything/domains/kernels.md):\n{}", t.trim()))
            .unwrap_or_default()
    }

    fn domain_note(&self) -> String {
        let spec = std::fs::read_to_string(self.p(".tfa/baseline/spec.yaml")).unwrap_or_default();
        let sim = spec.contains("role: sim_state");
        let rl = sim && spec.lines().any(|l| l.strip_prefix("algo_guess:").is_some_and(|v| !v.trim().is_empty() && v.trim() != "null"));
        let f = if rl { "rl-env.md" } else if sim { "sim.md" } else { return String::new() };
        std::fs::read_to_string(self.root.join("skills/training-fast-anything/domains").join(f))
            .map(|t| format!("\n\nDomain rules (skills/training-fast-anything/domains/{f}); the design follows them:\n{}", t.trim()))
            .unwrap_or_default()
    }

    fn first_target(&self) -> Option<(f64, f64, &'static str)> {
        let speed: J = load(&self.p(".tfa/baseline/speed.json")).ok()?;
        speed["env_steps_per_s"].as_f64().filter(|x| *x > 0.0)?;
        let step_us = speed["step_median_us"].as_f64().filter(|x| *x > 0.0)?;
        let summary: J = load(&self.p(".tfa/baseline/prof/summary.json")).unwrap_or(J::Null);
        let gpu = summary["kernels_total"].as_f64().unwrap_or(0.0) > 0.0 || summary["top_kernels"].as_array().is_some_and(|a| !a.is_empty());
        let (x, what) = if gpu { (FIRST_TARGET_X_TORCH, "the PyTorch GPU reference") } else { (FIRST_TARGET_X_CPU, "the CPU reference") };
        Some((x, step_us / x, what))
    }

    fn contract_kernels(&self) -> Vec<String> {
        crate::contract_types::Contract::load(&self.p(paths::CONTRACT)).map(|c| c.kernels.into_iter().map(|k| k.name).collect()).unwrap_or_default()
    }

    fn refresh_round(&mut self, r: usize, run_id: &str) {
        let rd = self.p(&format!(".tfa/final/rounds/r{r}"));
        let Ok(s) = load::<Speed>(&rd.join("speed.json")) else { return };
        let ran = self.fta_prof().and_then(|mut c| {
            c.args(["--json", "report"]).arg(rd.join("prof")).arg("--contract").arg(self.p(paths::CONTRACT));
            c.stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status().map_err(|e| e.to_string())
        });
        let g = crate::gap::write(&self.env.project, &rd.join("prof"), s.step_median_us, &rd.join("gap.json"), run_id, r);
        self.event(json!({"refreshed_round": r, "report": ran.map(|st| st.success()).unwrap_or(false), "gap": g.is_ok()}));
    }

    fn nondeterministic(&mut self, r: usize) -> Option<String> {
        if self.stub.is_some() || self.a.cpu || self.prog.in_place() {
            return None;
        }
        let job = std::path::absolute(self.p(&format!(".tfa/final/rounds/r{r}/prof/job"))).ok()?;
        let mut c = crate::util::command_from(&format!("{} --fta-final", self.run_cmd()), &self.env.project).ok()?;
        c.env("FTA_FINAL_OUT", &job).stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
        {
            let _g = crate::util::gpu_lock();
            c.env("FTA_GPU_LOCK_HELD", "1");
            let _ = c.status();
        }
        let o = crate::determinism::from_job(&job);
        self.event(json!({"determinism": {"round": r, "verdict": o.verdict}}));
        (o.verdict == "fail").then(|| crate::util::clip(&o.text, 600))
    }

    fn judge(&mut self) -> Option<Decision> {
        let gp = self.p(".tfa/gap.json");
        match crate::judge::evaluate(&self.env.project, &gp, true) {
            Ok((d, out)) => { self.event(json!({"judge": out})); Some(d) }
            Err(e) => { self.event(json!({"judge_error": e})); None }
        }
    }

    fn sol(&mut self) -> Res {
        let sa: SolArgs = parse(&[]);
        match crate::sol::run(self.env, &sa) {
            Ok(o) => self.event(json!({"sol": o.verdict})),
            Err(e) => self.event(json!({"sol_error": e})),
        }
        Ok(())
    }

    fn check_contract(&mut self) -> Res<(bool, String)> {
        let ca: ContractCheckArgs = parse(&[]);
        Ok(match crate::contract_check::run(self.env, &ca) {
            Ok(o) => (o.verdict == "pass", o.text),
            Err(e) => (false, e),
        })
    }

    fn spec_context(&mut self) -> String {
        let crs = crate::contract_check::open_requests(&self.env.project);
        let list = if crs.is_empty() { "none".to_string() } else { crs.iter().map(|(id, t)| format!("- {id}: {}", crate::util::clip(t, 300))).collect::<Vec<_>>().join("\n") };
        let spec = match crate::spec_check::run(self.env, None) {
            Ok(o) => format!("{}\n{}", o.verdict, crate::util::clip(o.text.trim(), 1500)),
            Err(e) => format!("error: {e}"),
        };
        format!("\n\nOpen change requests in SPEC.md ({}): fold each into the contract and SPEC.md, then delete its line.\n{list}\n\
            `tfa spec check` now: {spec}\nKeep SPEC.md current (glossary, claims with steps, design) so `tfa spec check` passes.", self.abs(paths::SPEC_DOC).display())
    }

    fn design_context(&mut self) -> String {
        let spec = crate::spec_types::Spec::load(&self.p(paths::SPEC)).ok();
        match crate::native_new::design_menu(&self.root, spec.as_ref()) {
            Ok(v) if !v.is_empty() => {
                self.event(json!({"design_menu": v.iter().map(|x| x.0.clone()).collect::<Vec<_>>()}));
                format!("\n\nTechniques from the ontology closest to this problem (analyses of 291 GPU training and simulation repos; `tfa explain <id>` gives one in full, `tfa onto search \"<need>\"` finds more). Weigh each against the GPU basics and the bounds from `tfa sol` before you write the contract, and name the ones you use in technique_ids:\n{}",
                    v.iter().map(|(id, d)| format!("- {id} - {d}")).collect::<Vec<_>>().join("\n"))
            }
            Ok(_) => String::new(),
            Err(e) => {
                self.event(json!({"design_menu_unavailable": e}));
                String::new()
            }
        }
    }

    fn plan(&mut self, task: String) -> Res<bool> {
        let mut extra = String::new();
        let menu = self.design_context();
        for round in 0..3 {
            let t = format!("{task}{menu}{}{extra}", self.spec_context());
            let job = Job { role: "planner", key: "plan".into(), cwd: self.env.project.clone(), prompt: self.prompt("planner", None, &t), round };
            let r = self.dispatch(vec![job])?;
            let (ok, text) = self.check_contract()?;
            if ok {
                return Ok(true);
            }
            let dead = r.iter().any(|x| x["stub"].is_null() && x["exit"].is_null() && x["log_bytes"].as_u64() == Some(0));
            if dead || !self.state["agents_unavailable"].is_null() {
                self.event(json!({"planner_stopped": if dead { "no exit code and an empty log" } else { "agents unavailable" }}));
                return Ok(false);
            }
            extra = format!("\n\nThe previous attempt failed `tfa contract check`:\n{text}\nFix native/contract.yaml and SPEC.md (fold every open change request and delete its line).");
        }
        Ok(false)
    }

    fn native_new(&mut self) -> Res<Outcome> {
        let na: NativeNewArgs = parse(&["--worktrees"]);
        let o = crate::native_new::run(self.env, &na)?;
        self.event(json!({"native_new": o.verdict}));
        Ok(o)
    }

    fn wt(&self, m: &str) -> PathBuf {
        self.p(paths::WORKTREES).join(m)
    }

    fn sync_wt(&self, m: &str) -> Res {
        let wt = self.wt(m);
        if !wt.exists() {
            git(&self.native(), &["worktree", "add", "-q", "-B", &format!("wt/{m}"), &wt.to_string_lossy(), &self.prog.branch])?;
            return Ok(());
        }
        let _ = git(&wt, &["checkout", "-q", "--", "status.json"]);
        if git(&wt, &["merge", "-q", "--no-edit", &self.prog.branch]).is_ok() {
            return Ok(());
        }
        let _ = git(&wt, &["merge", "--abort"]);
        git(&wt, &["-c", "user.name=tfa", "-c", "user.email=tfa@local", "merge", "-q", "--no-edit", "-X", "ours", &self.prog.branch]).map(|_| ())
    }

    fn wt_has_work(&self, m: &str) -> bool {
        let wt = self.wt(m);
        if !wt.exists() {
            return false;
        }
        let ahead = git(&wt, &["rev-list", "--count", &format!("{}..HEAD", self.prog.branch)]).map(|n| n.trim() != "0").unwrap_or(false);
        let dirty = git(&wt, &["status", "--porcelain", "--untracked-files=no"]).map(|o| o.lines().any(|l| !l.ends_with("status.json"))).unwrap_or(false);
        ahead || dirty
    }

    fn agent_wrote(&self, m: &str) -> bool {
        git(&self.native(), &["log", "--format=%s", &self.prog.branch]).map(|o| o.lines().any(|l| l.starts_with(&format!("{m}: ")))).unwrap_or(false)
    }

    fn commit_wt(&self, m: &str, msg: &str) -> Res<bool> {
        let wt = self.wt(m);
        if !wt.exists() {
            return Ok(false);
        }
        let _ = git(&wt, &["checkout", "-q", "--", "status.json"]);
        if wt.join("kbench.json").exists() {
            let _ = std::fs::create_dir_all(self.p(KBENCH_DIR));
            let _ = std::fs::copy(wt.join("kbench.json"), self.p(&format!("{KBENCH_DIR}/{m}.json")));
        }
        git(&wt, &["add", "-A", "--", "."])?;
        let _ = git(&wt, &["reset", "-q", "--", "status.json", "status.json.sha256", "verify.json", "verify_in", "verify_out", "kbench.json", "kbench_in", "Cargo.lock"]);
        if git(&wt, &["diff", "--cached", "--quiet"]).is_ok() {
            return Ok(false);
        }
        git(&wt, &["-c", "user.name=tfa", "-c", "user.email=tfa@local", "commit", "-q", "-m", msg])?;
        Ok(true)
    }

    fn merge_all(&mut self) -> Res<BTreeMap<String, String>> {
        let native = self.native();
        let mut conflicts = BTreeMap::new();
        let mods: Vec<String> = self.slot_modules().into_iter().filter(|m| self.wt(m).exists()).collect();
        for m in mods {
            self.commit_wt(&m, &format!("{m}: agent work"))?;
            if let Err(e) = git(&native, &["-c", "user.name=tfa", "-c", "user.email=tfa@local", "merge", "-q", "--no-edit", &format!("wt/{m}")]) {
                let files = git(&native, &["diff", "--name-only", "--diff-filter=U"]).unwrap_or_default();
                let _ = git(&native, &["merge", "--abort"]);
                self.event(json!({"merge_conflict": m, "error": e}));
                conflicts.insert(m.clone(), format!("merging your worktree into main conflicts in: {}
Your worktree now holds main merged under your version of each conflicting hunk; make the module consistent with main and the contract.
{}",
                    files.split_whitespace().collect::<Vec<_>>().join(", "), crate::util::clip(e.trim(), 400)));
            }
        }
        self.save()?;
        Ok(conflicts)
    }

    fn build(&mut self) -> Res<(bool, String)> {
        self.build_with(false)
    }

    fn build_with(&mut self, regions: bool) -> Res<(bool, String)> {
        let cmd = std::env::var("FTA_FLOW_BUILD").unwrap_or_else(|_| self.prog.build.clone());
        if cmd.trim().is_empty() {
            return Ok((true, String::new()));
        }
        let mut c = crate::util::command_from(&cmd, &self.native())?;
        c.env("CARGO_TARGET_DIR", self.native().join("target"));
        if self.a.cpu {
            c.env("FTA_NO_CUDA", "1");
        }
        if regions {
            c.env("FTA_NVCC_FLAGS", format!("{} -DFTA_REGIONS", std::env::var("FTA_NVCC_FLAGS").unwrap_or_default()).trim());
        }
        let o = c.output().map_err(|e| format!("{cmd}: {e}"))?;
        let text = format!("{}\n{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
        let errs: Vec<String> = error_lines(&text).into_iter().take(16).collect();
        self.event(if regions { json!({"build_regions": o.status.success()}) } else { json!({"build": o.status.success()}) });
        Ok((o.status.success(), errs.join("\n")))
    }

    fn spill_gate(&mut self) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        if self.a.cpu {
            return out;
        }
        let root = self.env.plugin_root().ok();
        let Ok(res) = crate::ptxas::measure(&self.env.project, root.as_deref(), crate::ptxas::sol_sm(&self.env.project)) else { return out };
        let Ok(c) = self.contract() else { return out };
        let slots = self.slot_modules();
        for k in &c.kernels {
            let Some(r) = res.get(&k.name) else { continue };
            if r.spill_store_bytes + r.spill_load_bytes > 0 && slots.contains(&k.module) {
                out.entry(k.module.clone()).or_insert_with(String::new).push_str(&format!(
                    "kernel {} spills registers to local memory ({} B stored, {} B loaded per thread at {} registers, local working set {} B; ptxas, before any measurement). Local memory lives in global DRAM (B3, P5): keep per-thread arrays small with constant indices under #pragma unroll, move data the block reuses to shared memory, and bring the spill to 0 B.\n",
                    k.name, r.spill_store_bytes, r.spill_load_bytes, r.regs, r.local_bytes()));
            }
        }
        self.event(json!({"spill_gate": out.keys().collect::<Vec<_>>()}));
        out
    }

    fn static_work(&mut self) -> Res {
        if self.a.cpu {
            return Ok(());
        }
        let root = self.env.plugin_root().ok();
        let r = crate::ptxas::measure(&self.env.project, root.as_deref(), crate::ptxas::sol_sm(&self.env.project));
        self.event(json!({"ptxas_resources": r.as_ref().map(|m| m.len()).map_err(|e| e.clone())}));
        self.sol()
    }

    fn has_phases(&self) -> bool {
        self.contract().map(|c| c.kernels.iter().any(|k| !k.phases.is_empty())).unwrap_or(false)
    }

    fn verify(&mut self) -> Res<Status> {
        self.stage("verify")?;
        if self.prog.check != crate::program::Check::Truth {
            let failure = crate::program::check(&self.prog, &self.env.project).unwrap_or_else(Some);
            let st = crate::program::status_of(failure.as_deref());
            st.save(&self.p(&self.prog.status))?;
            self.event(json!({"check": if failure.is_none() { "pass" } else { "fail" }, "text": failure.map(|f| crate::util::clip(&f, 600))}));
            self.save()?;
            return Ok(st);
        }
        let layers = std::env::var("FTA_FLOW_LAYERS").unwrap_or_else(|_| "L1,L2,L3".into());
        let run = self.run_cmd();
        let mut va: VerifyArgs = parse(&["--layers", &layers]);
        va.run = Some(PathBuf::from(&run));
        if self.a.cpu {
            std::env::set_var("FTA_DEVICE", "cpu");
        }
        match crate::verify::run(self.env, &va) {
            Ok(o) => self.event(json!({"verify": o.verdict, "text": crate::util::clip(&o.text, 600)})),
            Err(e) => self.event(json!({"verify_error": e})),
        }
        let st = self.status().unwrap_or(Status { modules: Default::default(), written_by: String::new(), at: 0 });
        self.event(json!({"status_failing": Self::failing_modules(&st)}));
        self.save()?;
        Ok(st)
    }

    fn failing_modules(st: &Status) -> BTreeMap<String, Vec<String>> {
        st.modules.iter().filter_map(|(m, ms)| {
            let bad: Vec<String> = ms.cases.iter().filter(|c| !c.pass).map(|c| format!("{} {}: {}", c.layer, c.name, c.last_fail.clone().unwrap_or_default())).collect();
            if bad.is_empty() { None } else { Some((m.clone(), bad)) }
        }).collect()
    }

    fn measure(&mut self, round: usize) -> Res<Option<Speed>> {
        self.stage("measure")?;
        let fp = crate::baseline::fta_prof_path(self.env, None)?;
        let mut c = self.fta_prof()?;
        let rel = format!(".tfa/final/rounds/r{round}/prof");
        let dir = std::path::absolute(self.p(&rel)).map_err(|e| e.to_string())?;
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let eps = load::<Speed>(&self.p(paths::SPEED)).map(|s| s.env_per_step).unwrap_or(1);
        let contract = std::path::absolute(self.p(paths::CONTRACT)).map_err(|e| e.to_string())?;
        c.args(["--json", "run", "--out"]).arg(&dir).args(["--budget", "60"]);
        if contract.exists() {
            c.arg("--contract").arg(&contract);
        }
        c.args(["--mode", if self.a.cpu { "trace" } else { "deep" }, "--top-k", "3", "--env-per-step", &eps.to_string(), "--"]);
        c.args(crate::program::argv(&self.run_cmd(), &self.native())).args(&self.prog.timed_args).current_dir(&self.env.project);
        let regions = !self.a.cpu && self.has_phases();
        c.env("FTA_FINAL_OUT", if regions { std::path::PathBuf::new() } else { dir.join("job") });
        if self.a.cpu {
            c.env("FTA_DEVICE", "cpu");
        }
        let stdout = std::fs::File::create(dir.join("measure.stdout")).map_err(|e| e.to_string())?;
        let stderr = std::fs::File::create(dir.join("measure.stderr")).map_err(|e| e.to_string())?;
        c.stdout(stdout).stderr(stderr).stdin(std::process::Stdio::null());
        let timeout: f64 = std::env::var("FTA_MEASURE_TIMEOUT").ok().and_then(|v| v.parse().ok()).unwrap_or(1800.0);
        if regions {
            let (ok, errs) = self.build_with(true)?;
            if !ok {
                self.event(json!({"build_regions_error": crate::util::clip(&errs, 600)}));
            }
        }
        let status = {
            let _g = crate::util::gpu_lock();
            let t0 = std::time::Instant::now();
            let mut ch = c.spawn().map_err(|e| format!("{}: {e}", fp.display()))?;
            let status = crate::util::wait_timeout(&mut ch, timeout);
            let t1 = std::time::Instant::now();
            let st = self.static_work();
            self.event(json!({"measure_s": (t1 - t0).as_secs_f64(), "static_work_s": t1.elapsed().as_secs_f64(), "static_work_error": st.err()}));
            status
        };
        let mut plain = String::new();
        if regions {
            let (ok, errs) = self.build_with(false)?;
            if !ok {
                self.event(json!({"build_error": crate::util::clip(&errs, 600)}));
            } else {
                let _g = crate::util::gpu_lock();
                for i in 0..PLAIN_RUNS {
                    let mut p = crate::util::command_from(&self.run_cmd(), &self.env.project)?;
                    p.arg("--fta-final").env("FTA_FINAL_OUT", if i == 0 { dir.join("job") } else { std::path::PathBuf::new() }).current_dir(&self.env.project).stdin(std::process::Stdio::null());
                    if let Ok(o) = p.output() {
                        plain += &String::from_utf8_lossy(&o.stdout);
                        plain += &String::from_utf8_lossy(&o.stderr);
                    }
                }
                let _ = std::fs::write(dir.join("plain.log"), &plain);
            }
        }
        let err_text = format!("{}\n{}", std::fs::read_to_string(dir.join("measure.stderr")).unwrap_or_default(), std::fs::read_to_string(dir.join("target.log")).unwrap_or_default());
        let summary: J = std::fs::read_to_string(dir.join("summary.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(J::Null);
        let commit = git(&self.native(), &["rev-parse", "HEAD"]).unwrap_or_default();
        let why = if status.is_none() { Some(format!("timed out after {timeout} s (FTA_MEASURE_TIMEOUT)")) } else if crate::util::tdr(&err_text) { Some("WDDM TDR: a kernel ran past the display watchdog".to_string()) } else if summary.is_null() { Some("no summary.json".to_string()) } else { None };
        if let Some(why) = why {
            self.event(json!({"measure_error": why, "stderr": err_text.lines().rev().take(8).collect::<Vec<_>>()}));
            self.state["measurements"].as_array_mut().unwrap().push(json!({"kind": "final", "round": round, "ok": false, "commit": commit, "error": why}));
            self.save()?;
            return Ok(None);
        }
        let mut speed = crate::baseline::speed_from(&summary, eps, &rel);
        let runs = |log: &str| -> Vec<(f64, f64)> {
            let mut v: Vec<(f64, f64)> = log.lines().filter_map(|l| {
                let r = l.strip_prefix("fta-final: ")?;
                let (n, rest) = r.split_once(" steps in ")?;
                let (ms, _) = rest.split_once(" ms")?;
                Some((n.trim().parse::<f64>().ok()?, ms.trim().parse::<f64>().ok()?))
            }).filter(|(n, ms)| *n > 0.0 && *ms > 0.0).collect();
            v.sort_by(|a, b| (a.1 / a.0).total_cmp(&(b.1 / b.0)));
            v
        };
        let mut found = runs(&plain);
        let plain_build = !found.is_empty();
        if !plain_build {
            found = runs(&std::fs::read_to_string(dir.join("target.log")).unwrap_or_default());
        }
        self.event(json!({"step_from_plain_build": plain_build}));
        if let (Some(lo), Some(hi)) = (found.first(), found.last()) {
            let spread = (hi.1 / hi.0) / (lo.1 / lo.0);
            if plain_build && spread > PLAIN_SPREAD_MAX {
                self.noisy = true;
                self.event(json!({"plain_runs_spread": spread}));
            }
        }
        if found.is_empty() && speed.steps_per_s <= 0.0 {
            let runs = crate::program::fastest(&self.run_cmd(), &self.native())?;
            found = runs.iter().filter(|r| r.ok).map(|r| (1.0, r.wall_us / 1e3)).collect();
            self.event(json!({"step_from_plain_runs": found.len()}));
        }
        if let Some(&(n, ms)) = found.first() {
            if n > 0.0 && ms > 0.0 {
                let sps = n / (ms / 1e3);
                self.event(json!({"measure_step_source": {"runner_steps_per_s": sps, "fta_prof_steps_per_s": speed.steps_per_s, "fta_prof_step_source": summary["steps"]["source"]}}));
                speed.steps_per_s = sps;
                speed.env_steps_per_s = sps * eps as f64;
                speed.step_median_us = 1e6 / sps;
                speed.measure_steps = n as u64;
            }
        }
        save(&dir.parent().unwrap().join("speed.json"), &speed)?;
        self.state["measurements"].as_array_mut().unwrap().push(json!({"kind": "final", "round": round, "ok": true, "env_steps_per_s": speed.env_steps_per_s, "step_us": speed.step_median_us, "prof": rel, "commit": commit}));
        self.save()?;
        Ok(Some(speed))
    }

    fn publish(&self, r: usize) -> Res {
        let src = self.p(&format!(".tfa/final/rounds/r{r}"));
        let dst = self.p(paths::FINAL_PROF);
        let _ = std::fs::remove_dir_all(&dst);
        std::fs::create_dir_all(&dst).map_err(|e| e.to_string())?;
        copy_into(&src.join("prof"), &dst)?;
        let mut s: Speed = load(&src.join("speed.json"))?;
        s.prof_dir = paths::FINAL_PROF.into();
        save(&self.p(".tfa/final/speed.json"), &s)
    }

    fn audit(&mut self) -> Res<Audit> {
        let aa: CardAuditArgs = parse(&[]);
        let o = crate::card_audit::run(self.env, &aa)?;
        self.event(json!({"audit": o.verdict}));
        load(&self.p(paths::AUDIT))
    }

    fn workers(&mut self, modules: &[String], round: usize) -> Res {
        let mut jobs = vec![];
        for m in modules {
            self.sync_wt(m)?;
            let task = format!("Write every kernel slot of module `{m}` (contract `modules.{m}.slots`) for the full problem size: write every slot; the harness builds and checks L1.");
            jobs.push(Job { role: "worker", key: m.clone(), cwd: self.wt(m), prompt: self.prompt("worker", Some(m), &task), round });
        }
        self.dispatch(jobs)?;
        self.questions(round)
    }

    fn questions(&mut self, round: usize) -> Res {
        for qround in 0..3 {
            let qp = self.p(paths::QUESTIONS);
            let rows = if qp.exists() { read_jsonl(&qp)? } else { vec![] };
            let answered: BTreeSet<String> = rows.iter().filter_map(|r| r["answer_to"].as_str().map(String::from)).collect();
            let routed: BTreeSet<String> = self.state["questions_routed"].as_array().unwrap().iter().filter_map(|v| v.as_str().map(String::from)).collect();
            let open: Vec<&J> = rows.iter().filter(|r| r["question"].is_string() && !answered.contains(r["id"].as_str().unwrap_or("")) && !routed.contains(r["id"].as_str().unwrap_or(""))).collect();
            if open.is_empty() {
                return Ok(());
            }
            let list = open.iter().map(|r| format!("- {} (module {}): {}", r["id"].as_str().unwrap_or(""), r["module"].as_str().unwrap_or("?"), r["question"].as_str().unwrap_or(""))).collect::<Vec<_>>().join("\n");
            let ids: Vec<String> = open.iter().filter_map(|r| r["id"].as_str().map(String::from)).collect();
            let task = format!("Workers asked spec questions. Answer each by adding the fact to .tfa/baseline/spec.yaml (what is computed, never code) and appending one line per answer to {}: {{\"answer_to\": \"<id>\", \"spec_keys\": [...], \"text\": \"...\"}}.\n{list}", paths::QUESTIONS);
            let job = Job { role: "planner", key: "answer".into(), cwd: self.env.project.clone(), prompt: self.prompt("planner", None, &task), round: qround };
            self.dispatch(vec![job])?;
            for id in &ids {
                self.state["questions_routed"].as_array_mut().unwrap().push(json!(id));
            }
            let rows = read_jsonl(&qp).unwrap_or_default();
            let mut ask: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for r in &rows {
                if let Some(id) = r["answer_to"].as_str().filter(|id| ids.iter().any(|x| x == id)) {
                    let m = rows.iter().find(|q| q["id"].as_str() == Some(id)).and_then(|q| q["module"].as_str()).unwrap_or("").to_string();
                    ask.entry(m).or_default().push(format!("{id}: {}", r["text"].as_str().unwrap_or("")));
                }
            }
            self.event(json!({"questions": ids, "answered_for": ask.keys().collect::<Vec<_>>()}));
            let mods: Vec<String> = ask.keys().filter(|m| !m.is_empty() && self.wt(m).exists()).cloned().collect();
            for m in &mods {
                let task = format!("Your spec question was answered in .tfa/baseline/spec.yaml:\n{}\nContinue module `{m}`: write every slot; the harness builds and checks L1.", ask[m].join("\n"));
                let job = Job { role: "worker", key: m.clone(), cwd: self.wt(m), prompt: self.prompt("worker", Some(m), &task), round: round + 1 + qround };
                self.dispatch(vec![job])?;
            }
            self.save()?;
        }
        Ok(())
    }

    fn repairs(&mut self, items: BTreeMap<String, String>, round: usize) -> Res {
        let mut jobs = vec![];
        for (m, item) in items {
            self.sync_wt(&m)?;
            let stuck_file = self.p(&format!(".tfa/stuck/{m}.json"));
            let stuck = load::<J>(&stuck_file).ok().and_then(|j| j["failure"].as_str().map(|f| format!("\nYour module's previous session ended while this check still failed (it stopped {} times on the same failure); start from it:\n{}\n", j["blocked_stops"], crate::util::clip(f, 1500))));
            if stuck.is_some() {
                let _ = std::fs::remove_file(&stuck_file);
                self.event(json!({"stuck_read": m}));
            }
            let item = format!("{}{item}", stuck.unwrap_or_default());
            let task = format!("Repair item for module `{m}` (round {round}):\n{item}\nThe numbers above are the harness's measurement (end-measurement deep pass stage share, disasm stall causes, ptxas spills, registers and local working set when pasted); act on them. Inputs for verify failures: {}{}. The design is fixed after the first plan; every change happens here, in your module, as large as the measurement asks for.{}",
                self.abs(paths::VERIFY).display(), if self.p(paths::BISECT).exists() { format!(" and {}", self.abs(paths::BISECT).display()) } else { String::new() }, self.kernel_rules());
            jobs.push(Job { role: "repair", key: m.clone(), cwd: self.wt(&m), prompt: self.prompt("repair", Some(&m), &task), round });
        }
        self.dispatch(jobs)?;
        Ok(())
    }


    fn fail(&mut self, why: &str) {
        if self.state["fail"].is_null() {
            self.state["fail"] = json!(why);
        }
        self.event(json!({"fail": why}));
    }

    fn fta_prof(&self) -> Res<Command> {
        let fp = crate::baseline::fta_prof_path(self.env, None)?;
        Ok(if fp.extension().is_some_and(|e| e == "py") {
            let mut c = Command::new(crate::util::resolve_prog(&crate::baseline::python(None)));
            c.arg(&fp);
            c
        } else {
            Command::new(&fp)
        })
    }

    fn diagnose(&mut self, round: usize, kernels: &[String]) -> BTreeMap<String, (String, usize)> {
        let prof = self.abs(&format!(".tfa/final/rounds/r{round}/prof"));
        let res = crate::ptxas::load(&self.env.project);
        let an: J = load(&prof.join("analysis.json")).unwrap_or(J::Null);
        let names: Vec<String> = self.contract().map(|c| c.kernels.iter().map(|k| k.name.clone()).collect()).unwrap_or_default();
        let dir = self.abs(".tfa/diag");
        let _ = std::fs::create_dir_all(&dir);
        let mut out = BTreeMap::new();
        let mut disasm: BTreeMap<String, Result<std::process::Child, String>> = BTreeMap::new();
        if !self.a.cpu {
            for k in kernels {
                let file = dir.join(format!("r{round}_{k}.disasm.txt"));
                let ch = self.fta_prof().and_then(|mut c| {
                    let f = std::fs::File::create(&file).map_err(|e| e.to_string())?;
                    let f2 = f.try_clone().map_err(|e| e.to_string())?;
                    c.arg("disasm").args(shell_split(&self.run_cmd()).into_iter().take(1)).arg("--from").arg(&prof).args(["--kernel", k, "--top", "5"]).current_dir(&self.env.project).stdout(f).stderr(f2).stdin(std::process::Stdio::null());
                    c.spawn().map_err(|e| e.to_string())
                });
                disasm.insert(k.clone(), ch);
            }
        }
        for k in kernels {
            let mut lines = vec![];
            let mut evidence = 0;
            match res.as_ref().and_then(|m| m.get(k)) {
                Some(r) => {
                    evidence += 1;
                    lines.push(format!("ptxas: {} regs, {} B stack, spill store/load {}/{} B, local working set {} B per thread, {} B smem", r.regs, r.stack_bytes, r.spill_store_bytes, r.spill_load_bytes, r.local_bytes(), r.smem_bytes));
                }
                None => lines.push("ptxas: no resources recorded for this kernel".into()),
            }
            for f in an["analysis"]["findings"].as_array().into_iter().flatten().filter(|f| crate::gap::owner(&names, f["where"].as_str().or(f["where_"].as_str()).unwrap_or("")).is_some_and(|o| o == k)) {
                evidence += 1;
                lines.push(format!("deep pass {}: {}", f["id"].as_str().unwrap_or(""), crate::util::clip(f["evidence"].as_str().unwrap_or(""), 240)));
            }
            if let Some(ch) = disasm.remove(k) {
                let file = dir.join(format!("r{round}_{k}.disasm.txt"));
                let ran = ch.and_then(|mut ch| crate::util::wait_timeout(&mut ch, 300.0).filter(|s| s.success()).map(|_| ()).ok_or_else(|| "fta-prof disasm failed or timed out".to_string()));
                match ran {
                    Ok(()) => {
                        evidence += 1;
                        lines.push(format!("disasm (stall causes per hot line):\n{}", crate::util::clip(std::fs::read_to_string(&file).unwrap_or_default().trim(), 1500)));
                    }
                    Err(e) => lines.push(format!("disasm: {e}")),
                }
            }
            let text = lines.join("\n");
            let _ = std::fs::write(dir.join(format!("r{round}_{k}.txt")), &text);
            out.insert(k.clone(), (text, evidence));
        }
        self.event(json!({"diagnosed": {"round": round, "kernels": kernels}}));
        out
    }

    fn sanitize(&mut self, round: usize, kernel: &str) -> String {
        if self.a.cpu {
            return String::new();
        }
        let out = self.abs(&format!(".tfa/diag/r{round}_{kernel}.check"));
        let ran = self.fta_prof().and_then(|mut c| {
            c.args(["--json", "check", "--tool", "racecheck,nan", "--max-launches", "4", "--timeout", "600", "--out"]).arg(&out);
            if self.contract_kernels().iter().any(|k| k == kernel) {
                c.args(["--kernel", kernel]);
            }
            c.arg("--");
            c.args(shell_split(&self.run_cmd())).arg("--fta-final").env("FTA_FINAL_OUT", "").current_dir(&self.env.project).stdin(std::process::Stdio::null());
            let _g = crate::util::gpu_lock();
            c.output().map_err(|e| e.to_string())
        });
        let text = match ran {
            Ok(o) => {
                let v: J = serde_json::from_slice(&o.stdout).unwrap_or(J::Null);
                let fs: Vec<String> = v["findings"].as_array().into_iter().flatten().take(5)
                    .map(|f| format!("- {} at {}: {}", f["id"].as_str().unwrap_or(""), f["where_"].as_str().unwrap_or(""), crate::util::clip(f["evidence"].as_str().unwrap_or(""), 200))).collect();
                let log = std::fs::read_to_string(out.join("target.log")).unwrap_or_default();
                let crash: Vec<&str> = log.lines().filter(|l| l.contains("error")).take(3).collect();
                let code = v["exit_code"].as_i64().unwrap_or(0);
                let unchecked = v["launches_unchecked"].as_u64().unwrap_or(0);
                if code != 0 || unchecked > 0 || !crash.is_empty() {
                    format!("The harness race and NaN check on `{kernel}` did not finish clean: the app exited with code {code}, {unchecked} launch(es) unchecked, {} error site(s); app log:\n{}\n{}\n(.tfa/diag/r{round}_{kernel}.check)", v["errors"], crash.join("\n"), fs.join("\n"))
                } else {
                    format!("The harness race and NaN check on `{kernel}`: {} error site(s)\n{}", v["errors"], fs.join("\n"))
                }
            }
            Err(e) => format!("The harness race and NaN check could not run: {e}"),
        };
        self.event(json!({"sanitized": {"round": round, "kernel": kernel}}));
        text
    }

    fn snapshot(&self, round: usize) {
        let _ = std::fs::copy(self.p(paths::SOL), self.p(&format!(".tfa/final/rounds/r{round}/sol.json")));
    }

    fn restore(&mut self, round: usize, commit: &str) {
        let native = self.native();
        let _ = git(&native, &["reset", "-q", "--hard", commit]);
        for m in self.slot_modules() {
            let wt = self.wt(&m);
            if wt.exists() { let _ = git(&wt, &["reset", "-q", "--hard", commit]); }
        }
        let snap = self.p(&format!(".tfa/final/rounds/r{round}/sol.json"));
        if snap.exists() {
            let _ = std::fs::copy(&snap, self.p(paths::SOL));
        } else {
            let _ = self.sol();
        }
    }


    fn loop_done(&self, speed_cycles: usize, best_cycle: usize) -> bool {
        speed_cycles >= self.a.speed_repairs.unwrap_or(usize::MAX) || speed_cycles - best_cycle >= PLATEAU_ROUNDS
    }

    fn record_round(&mut self, line: &str) {
        let path = self.p(paths::SPEC_DOC);
        let mut t = std::fs::read_to_string(&path).unwrap_or_default();
        let entry = format!("- {line}\n");
        match t.find("\n## Rounds") {
            Some(h) => {
                let body = h + "\n## Rounds".len();
                let end = t[body..].find("\n## ").map(|e| body + e + 1).unwrap_or(t.len());
                let at = if t[..end].ends_with("\n\n") { end - 1 } else { end };
                let pre = if t[..at].ends_with('\n') { "" } else { "\n" };
                t.insert_str(at, &format!("{pre}{entry}"));
            }
            None => t = format!("{}\n\n## Rounds\n\n{entry}", t.trim_end()),
        }
        let _ = std::fs::write(&path, t);
        self.event(json!({"round_record": line}));
    }

    fn rounds_text(&self) -> String {
        let t = std::fs::read_to_string(self.p(paths::SPEC_DOC)).unwrap_or_default();
        let Some(h) = t.find("\n## Rounds") else { return String::new() };
        let body = &t[h + 1..];
        let sec = body[3..].find("\n## ").map(|e| &body[..e + 3]).unwrap_or(body);
        let cut = sec.char_indices().rev().nth(ROUNDS_PROMPT_CHARS).map(|(i, _)| i).unwrap_or(0);
        format!("\nSPEC.md {}", &sec[cut..])
    }

    fn back_to_best(&mut self, best: &Option<(usize, f64, String)>, best_cycle: usize, fix_cycles: &mut usize, speed_cycles: &mut usize, note: &mut Option<String>, why: &str) -> bool {
        let Some((r, _, commit)) = best.clone() else { return false };
        if self.loop_done(*speed_cycles, best_cycle) || !self.state["agents_unavailable"].is_null() {
            return false;
        }
        self.record_round(&format!("Round result: failed ({why}), reverted to round {r}"));
        self.restore(r, &commit);
        self.event(json!({"back_to_best": r, "why": why}));
        *note = Some(format!("The previous round's change was reverted to the best verified build (round {r}) because {why} after the repair budget; take a different route."));
        *fix_cycles = 0;
        *speed_cycles += 1;
        true
    }

    fn in_place_item(&self, round: usize, step_us: f64) -> String {
        let base = load::<Speed>(&self.p(paths::SPEED)).map(|b| format!(", the reference's {:.1} us", b.step_median_us)).unwrap_or_default();
        let prof = format!(".tfa/final/rounds/r{round}/prof");
        format!("Make `{run}` faster: one run takes {step_us:.1} us (fastest of {n} plain runs{base}). The profile of that run is {prof} (report.md, flame graphs, summary.json); its report starts:\n{head}\nTake the hottest functions first.",
            run = self.prog.run, n = crate::program::PLAIN_RUNS, head = crate::program::hot_lines(&self.p(&prof), 40))
    }

    fn speed_repairs(&mut self, items: BTreeMap<String, String>, round: usize) -> Res {
        self.repairs(items.clone(), round)?;
        let idle: BTreeMap<String, String> = items.into_iter().filter(|(m, _)| !self.wt_has_work(m))
            .map(|(m, v)| (m, format!("No change made: your worktree is unchanged after the previous session. Make the change this item asks for.\n{v}"))).collect();
        if idle.is_empty() {
            return Ok(());
        }
        self.event(json!({"speed_repair_no_change": idle.keys().collect::<Vec<_>>()}));
        let mods: Vec<String> = idle.keys().cloned().collect();
        self.repairs(idle, round)?;
        let still: Vec<String> = mods.into_iter().filter(|m| !self.wt_has_work(m)).collect();
        if !still.is_empty() {
            self.event(json!({"speed_repair_noop": still}));
        }
        Ok(())
    }

    fn go(&mut self) -> Res<Outcome> {
        self.stage("doctor")?;
        if self.stub.is_none() && crate::util::which("claude").is_none() {
            return Ok(Outcome::fail("claude not on PATH", "install Claude Code, or --agents stub:<dir>"));
        }
        if self.stub.is_none() {
            let d = crate::agent::doctor(&self.env.project, false);
            let missing: Vec<String> = d.data["tools"].as_array().into_iter().flatten().filter(|t| t["ok"] != json!(true)).filter_map(|t| t["tool"].as_str().map(String::from)).collect();
            self.event(json!({"doctor": d.verdict, "missing": missing}));
            if d.verdict != "pass" {
                self.save()?;
                return Ok(Outcome::fail("tfa doctor: a required tool is missing", &d.text));
            }
        }
        if let Some(o) = self.baseline()? {
            self.save()?;
            return Ok(o);
        }
        if !self.prog.in_place() {
            if let Some(o) = self.design()? {
                self.save()?;
                return Ok(o);
            }
        }
        self.run_loop()
    }

    fn design(&mut self) -> Res<Option<Outcome>> {
        self.stage("sol")?;
        self.sol()?;
        self.stage("plan")?;
        let generated = self.native().join("Cargo.toml").exists();
        let (cok, ctext) = if self.p(paths::CONTRACT).exists() { self.check_contract()? } else { (false, String::new()) };
        if generated && !cok {
            self.event(json!({"contract_check": crate::util::clip(&ctext, 400)}));
        } else if !cok {
            let task = "Write native/contract.yaml for a new, fast native program computing what .tfa/baseline/spec.yaml records. \
                Include an L3 statistics buffer (`truth: l3/<name>` for every name in .tfa/baseline/truth/l3.safetensors, with a count buffer `<buffer>_n`) so L3 can be verified, and a `setup:` list plus `truth:`/`init:` for every persistent buffer so training starts from the reference's initial state (see contract.md, rule initial-state). \
                Design it new for this hardware and the lower bounds in .tfa/sol.json; the contract shape is in skills/training-fast-anything/contract-shape.md (kernels follow the step's data on chip, not the reference's functions). \
                Write SPEC.md's glossary, design and claims with steps. The flow runs `tfa native new`, `tfa sol` and the measurement.".to_string()
                + DESIGN_START
                + &self.first_target().map(|(x, t, what)| format!(" Target: the first measured build is at least {x:.0}x {what}, a step of at most {t:.1} us, and later rounds only polish it, so the skeleton is chosen here with headroom.")).unwrap_or_default()
                + &self.domain_note();
            if !self.plan(task)? {
                return Ok(Some(Outcome::fail("planner: contract check never passed", "see .tfa/flow.json and tfa contract check")));
            }
        }
        self.sol()?;
        self.stage("generate")?;
        if !self.native().join("Cargo.toml").exists() {
            let o = self.native_new()?;
            if o.verdict != "pass" {
                return Ok(Some(o));
            }
        }
        self.stage("fill")?;
        let todo: Vec<String> = {
            let st = self.status().unwrap_or(Status { modules: Default::default(), written_by: String::new(), at: 0 });
            let bad = Self::failing_modules(&st);
            self.slot_modules().into_iter().filter(|m| bad.contains_key(m) || !st.modules.contains_key(m)).collect()
        };
        let todo: Vec<String> = todo.into_iter().filter(|m| !self.wt_has_work(m) && !self.agent_wrote(m)).collect();
        self.workers(&todo, 0)?;
        Ok(None)
    }

    fn run_loop(&mut self) -> Res<Outcome> {
        let mut best: Option<(usize, f64, String)> = self.state["best"]["commit"].as_str().map(|c| {
            (self.state["best"]["round"].as_u64().unwrap_or(0) as usize, self.state["best"]["env_steps_per_s"].as_f64().unwrap_or(0.0), c.to_string())
        });
        let mut verified_once = false;
        let mut fix_cycles = 0usize;
        let mut speed_cycles = 0usize;
        let mut note: Option<String> = None;
        let mut best_cycle = 0usize;
        let mut refreshed: BTreeSet<usize> = BTreeSet::new();
        let mut remeasured = false;
        let max = self.a.max_repairs;
        let run_id = self.state["started"].to_string();
        let mut measured_round = if best.is_some() {
            std::fs::read_dir(self.p(".tfa/final/rounds")).into_iter().flatten().flatten()
                .filter_map(|e| e.file_name().to_str()?.strip_prefix('r')?.parse::<usize>().ok()).max().map(|n| n + 1).unwrap_or(0)
        } else { 0 };
        loop {
            self.stage("merge")?;
            let conflicts = self.merge_all()?;
            if !conflicts.is_empty() {
                if fix_cycles >= max.max(1) || !self.state["agents_unavailable"].is_null() {
                    if self.back_to_best(&best, best_cycle, &mut fix_cycles, &mut speed_cycles, &mut note, "its merge left conflicts") { continue; }
                    break;
                }
                fix_cycles += 1;
                self.repairs(conflicts, fix_cycles + speed_cycles)?;
                continue;
            }
            self.stage("build")?;
            let (built, errs) = self.build()?;
            if !built {
                if fix_cycles >= max.max(1) || !self.state["agents_unavailable"].is_null() {
                    if self.back_to_best(&best, best_cycle, &mut fix_cycles, &mut speed_cycles, &mut note, "it did not build") { continue; }
                    break;
                }
                fix_cycles += 1;
                let cycles = fix_cycles + speed_cycles;
                let dirs: Vec<(String, String)> = self.contract().map(|c| crate::codegen::slot_modules(&c).into_iter().filter_map(|m| c.modules.get(&m).map(|d| (m.clone(), d.dir.clone()))).collect()).unwrap_or_default();
                let mut owners = build_owners(&errs, &dirs);
                if owners.is_empty() { owners = self.slot_modules().into_iter().collect(); }
                let build = std::env::var("FTA_FLOW_BUILD").unwrap_or_else(|_| self.prog.build.clone());
                self.repairs(owners.into_iter().map(|m| (m, format!("`{build}` fails:\n{errs}"))).collect(), cycles)?;
                continue;
            }
            if fix_cycles < max && self.state["agents_unavailable"].is_null() {
                let spills = self.spill_gate();
                if !spills.is_empty() {
                    fix_cycles += 1;
                    let cycles = fix_cycles + speed_cycles;
                    self.stage("repair")?;
                    self.repairs(spills, cycles)?;
                    continue;
                }
            }
            let st = self.verify()?;
            if !st.all_pass() || st.modules.is_empty() {
                if fix_cycles >= max || !self.state["agents_unavailable"].is_null() {
                    if self.back_to_best(&best, best_cycle, &mut fix_cycles, &mut speed_cycles, &mut note, "it failed verify") { continue; }
                    break;
                }
                fix_cycles += 1;
                let cycles = fix_cycles + speed_cycles;
                let bad = Self::failing_modules(&st);
                let slots = self.slot_modules();
                let mut items: BTreeMap<String, String> = bad.iter().filter(|(m, _)| slots.contains(m)).map(|(m, v)| (m.clone(), format!("tfa verify failures:\n{}", v.join("\n")))).collect();
                let outside: Vec<String> = bad.keys().filter(|m| !slots.contains(m)).cloned().collect();
                if !outside.is_empty() {
                    let mut ba: BisectArgs = parse(&["--modules", "all"]);
                    ba.run = PathBuf::from(self.run_cmd());
                    let b = crate::bisect::run(self.env, &ba);
                    let bj: J = load(&self.p(paths::BISECT)).unwrap_or(J::Null);
                    self.event(json!({"bisect": b.map(|o| o.verdict).unwrap_or_else(|e| e)}));
                    let culprits: Vec<String> = ["culprits", "modules", "failing"].iter().filter_map(|k| bj[*k].as_array()).flatten().filter_map(|v| v.as_str().map(String::from)).filter(|m| slots.contains(m)).collect();
                    for m in &culprits {
                        items.entry(m.clone()).or_insert_with(|| format!("tfa bisect --modules all points at this module for: {}", outside.join(", ")));
                    }
                    if culprits.is_empty() && items.is_empty() {
                        let why = outside.iter().map(|m| format!("{m}: {}", bad[m].join("; "))).collect::<Vec<_>>().join("\n");
                        for m in &slots {
                            items.insert(m.clone(), format!("tfa verify fails outside slot modules and bisect names no slot module; the slots feed it:\n{why}"));
                        }
                    }
                }
                self.stage("repair")?;
                self.repairs(items, cycles)?;
                continue;
            }
            verified_once = true;
            let native = self.native();
            let _ = git(&native, &["add", "-A", "--", "."]);
            let _ = git(&native, &["-c", "user.name=tfa", "-c", "user.email=tfa@local", "commit", "-q", "-m", &format!("verified build, round {measured_round}")]);
            let round = measured_round;
            measured_round += 1;
            let sp = self.measure(round)?;
            let busy = if std::mem::take(&mut self.noisy) { " (its plain runs differed by more than 10 %: another program shared the GPU; the step is the fastest run)" } else { "" };
            let Some(s) = sp else {
                if self.back_to_best(&best, best_cycle, &mut fix_cycles, &mut speed_cycles, &mut note, "its end measurement failed") { continue; }
                self.fail(&format!("end measurement of round {round} failed"));
                break;
            };
            self.snapshot(round);
            let commit = git(&native, &["rev-parse", "HEAD"]).unwrap_or_default();
            let mut reverted: Option<String> = None;
            let rd = self.p(&format!(".tfa/final/rounds/r{round}"));
            match crate::gap::write(&self.env.project, &rd.join("prof"), s.step_median_us, &rd.join("gap.json"), &run_id, round) {
                Ok(g) => self.event(json!({"gap": {"round": round, "step_us": g["step_us"], "design_us": g["design_us"], "x_over_design": g["x_over_design"], "kernel_sum_us": g["kernel_sum_us"], "idle_us": g["idle_us"], "bound_broken": g["bound_broken"]}})),
                Err(e) => self.event(json!({"gap_error": e})),
            }
            for e in std::fs::read_dir(self.p(KBENCH_DIR)).into_iter().flatten().flatten() {
                let _ = std::fs::copy(e.path(), rd.join(format!("kbench_{}", e.file_name().to_string_lossy())));
            }
            let _ = std::fs::remove_dir_all(self.p(KBENCH_DIR));
            let faster = best.as_ref().map(|b| s.env_steps_per_s > b.1 * 1.02).unwrap_or(true);
            let nondet = if faster && best.is_some() { self.nondeterministic(round) } else { None };
            let kept = faster && nondet.is_none();
            self.record_round(&format!("Round {round} result: {:.1} us/step, {}{busy}", s.step_median_us, if kept { "kept as the new best".to_string() } else if let Some(d) = &nondet { format!("reverted: faster but not deterministic ({})", crate::util::clip(d, 200)) } else { "reverted (not 2% faster than the best)".to_string() }));
            if kept {
                best = Some((round, s.env_steps_per_s, commit.clone()));
                best_cycle = speed_cycles;
                self.publish(round)?;
            } else if let Some(b) = best.clone() {
                let phases = |r: usize| -> BTreeMap<String, f64> {
                    let g: J = load(&self.p(&format!(".tfa/final/rounds/r{r}/gap.json"))).unwrap_or(J::Null);
                    g["kernels"].as_array().into_iter().flatten().flat_map(|k| k["phases"].as_array().cloned().unwrap_or_default().into_iter().filter_map(move |p| Some((format!("{}/{}", k["kernel"].as_str().unwrap_or(""), p["phase"].as_str()?), p["us_per_step"].as_f64()?)))).collect()
                };
                let (now, was) = (phases(round), phases(b.0));
                let mut diff: Vec<(String, f64, f64)> = now.iter().filter_map(|(k, v)| was.get(k).map(|w| (k.clone(), *w, *v))).collect();
                diff.sort_by(|x, y| (y.2 - y.1).total_cmp(&(x.2 - x.1)));
                let lines: Vec<String> = diff.iter().map(|(k, w, v)| format!("  {k}: {w:.1} -> {v:.1} us/step")).collect();
                let by_phase = if lines.is_empty() { String::new() } else { format!(" Phase times, best round -> this round (.tfa/final/rounds/r{round}/gap.json):\n{}", lines.join("\n")) };
                reverted = Some(match &nondet {
                    Some(d) => format!("Round {round} ({:.0} env-steps/s) was faster than the best verified build (round {}, {:.0} env-steps/s) but two launches with the same seed wrote different outputs, so it was reverted; keep its speed idea and make it deterministic (no order-dependent atomics or races):\n{d}{by_phase}", s.env_steps_per_s, b.0, b.1),
                    None => format!("Round {round} ({:.0} env-steps/s) was not faster than the best verified build (round {}, {:.0} env-steps/s) and was reverted; do not repeat that change.{by_phase}", s.env_steps_per_s, b.0, b.1),
                });
                self.restore(b.0, &b.2);
                self.event(json!({"reverted_round": round, "to_round": b.0, "commit": b.2}));
            }
            if let Some(b) = best.clone() {
                if b.0 != round && refreshed.insert(b.0) {
                    self.refresh_round(b.0, &run_id);
                }
                let _ = std::fs::copy(self.p(&format!(".tfa/final/rounds/r{}/gap.json", b.0)), self.p(".tfa/gap.json"));
            }
            self.state["best"] = json!(best.as_ref().map(|b| json!({"round": b.0, "env_steps_per_s": b.1, "commit": b.2})));
            self.save()?;
            let au = {
                let keep = self.p(paths::FINAL_PROF);
                let tmp_best = best.clone();
                let _ = std::fs::remove_dir_all(&keep);
                std::fs::create_dir_all(&keep).map_err(|e| e.to_string())?;
                copy_into(&self.p(&format!(".tfa/final/rounds/r{round}/prof")), &keep)?;
                let au = self.audit().unwrap_or(Audit { verdict: crate::audit_types::AuditVerdict::Clean, items: BTreeMap::new(), sol_table: vec![] });
                let _ = std::fs::copy(self.p(paths::AUDIT), self.p(&format!(".tfa/final/rounds/r{round}/audit.json")));
                if let Some(b) = tmp_best {
                    self.publish(b.0)?;
                }
                au
            };
            let gap: J = load(&self.p(".tfa/gap.json")).unwrap_or(J::Null);
            let gap_items = crate::gap::items(&gap);
            let best_round = best.as_ref().map(|b| b.0).unwrap_or(round);
            let measured = gap["kernels"].as_array().is_some_and(|a| a.iter().any(|r| r["measured_us_per_step"].is_number()));
            let decision = if measured { self.judge() } else { None };
            if matches!(decision, Some(Decision::Remeasure { .. })) && !remeasured {
                remeasured = true;
                self.event(json!({"remeasure": round}));
                continue;
            }
            remeasured = false;
            let stop = match &decision {
                Some(Decision::Stop { .. }) => true,
                Some(_) => false,
                None => !self.prog.in_place() && au.verdict == crate::audit_types::AuditVerdict::Clean && gap_items.is_empty(),
            };
            if stop || self.loop_done(speed_cycles, best_cycle) || !self.state["agents_unavailable"].is_null() {
                self.event(json!({"loop_end": if stop { "judge stop" } else if speed_cycles - best_cycle >= PLATEAU_ROUNDS { "no new best build in the last rounds" } else if self.state["agents_unavailable"].is_null() { "speed repair cap" } else { "agents unavailable" }, "rounds": speed_cycles, "best_round": best.as_ref().map(|b| b.0)}));
                break;
            }
            speed_cycles += 1;
            let cycles = fix_cycles + speed_cycles;
            self.stage("repair")?;
            let step_overhead = gap.is_null() || gap["step"]["classes"].as_array().is_some_and(|a| !a.is_empty());
            let structural: Vec<String> = au.structural().iter().filter(|_| step_overhead).map(|i| format!("{} {} {:.1}% {}: {}", i.module, i.finding, i.severity * 100.0, i.kernel.as_deref().unwrap_or("-"), i.evidence)).collect();
            let slots = self.slot_modules();
            let kernel_module: BTreeMap<String, String> = gap["kernels"].as_array().into_iter().flatten()
                .filter_map(|r| Some((r["kernel"].as_str()?.to_string(), r["module"].as_str().unwrap_or("runner").to_string()))).collect();
            let (mut structural, focus, diagnose): (Vec<String>, Option<BTreeSet<String>>, Option<(String, String, String)>) = match &decision {
                Some(Decision::Replan { reason, kernels }) => (vec![format!("judge: {reason}; largest design bounds: {}\n{}", kernels.join(", "), crate::gap::why_slow_lines(&gap, &[]))], Some(BTreeSet::new()), None),
                Some(Decision::Diagnose { kernel, hypothesis }) => {
                    let m = kernel_module.get(kernel).cloned().unwrap_or_else(|| "runner".into());
                    let check = self.sanitize(best_round, kernel);
                    let f = if kernel_module.contains_key(kernel) { Some([m.clone()].into()) } else { None };
                    (structural, f, Some((m, kernel.clone(), format!("Diagnose `{kernel}` first; judge hypothesis: {hypothesis}\n{check}").trim_end().to_string())))
                }
                Some(Decision::Repair { kernels, .. }) => (structural, Some(kernels.iter().filter_map(|k| kernel_module.get(k).cloned()).collect()), None),
                _ => (structural, None, None),
            };
            let mut items: BTreeMap<String, String> = BTreeMap::new();
            let tech_ids: BTreeSet<String> = au.items.values().flatten().filter(|i| i.level != "structural").flat_map(|i| i.techniques.iter().take(TECHNIQUES_PER_ITEM).cloned()).collect();
            let briefs = crate::agent::technique_briefs(&self.root, &tech_ids);
            for (m, v) in &au.items {
                if focus.as_ref().is_some_and(|f| !f.contains(m)) { continue; }
                let s: Vec<String> = v.iter().filter(|i| i.level != "structural").map(|i| format!("- {} {} {:.0}% of step: {}{}", i.kernel.as_deref().unwrap_or("-"), i.finding, i.severity * 100.0, crate::util::clip(&i.evidence, 160), if i.techniques.is_empty() { String::new() } else { format!("\n  techniques from the ontology (tfa explain <id> for more uses, tfa onto search for others):\n{}", i.techniques.iter().take(TECHNIQUES_PER_ITEM).map(|t| format!("  - {}", briefs.get(t).cloned().unwrap_or_else(|| t.clone()))).collect::<Vec<_>>().join("\n")) })).collect();
                if !s.is_empty() && slots.contains(m) {
                    items.insert(m.clone(), format!("audit items (bottlenecks of the end measurement; take the kernel below its lower bounds):\n{}", s.join("\n")));
                }
            }
            let gap_items: BTreeMap<String, String> = gap_items.into_iter().filter(|(m, _)| focus.as_ref().is_none_or(|f| f.contains(m))).collect();
            if let Some((m, _, h)) = &diagnose {
                if slots.contains(m) {
                    let e = items.entry(m.clone()).or_default();
                    *e = if e.is_empty() { h.clone() } else { format!("{h}\n{e}") };
                } else {
                    structural.push(format!("{m}: {h}"));
                }
            }
            for (m, g) in &gap_items {
                if slots.contains(m) {
                    let e = items.entry(m.clone()).or_default();
                    *e = if e.is_empty() { g.clone() } else { format!("{g}\n\nAlso from the profiler audit:\n{e}") };
                } else {
                    structural.push(format!("gap outside slot modules ({m}):\n{g}"));
                }
            }
            let mut targets: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for m in items.keys() {
                let mut ks: Vec<(f64, String)> = gap["kernels"].as_array().into_iter().flatten()
                    .filter(|r| r["module"].as_str() == Some(m.as_str()) && r["gap_us"].as_f64().unwrap_or(0.0) > 0.0)
                    .filter_map(|r| Some((r["gap_us"].as_f64()?, r["kernel"].as_str()?.to_string()))).collect();
                ks.sort_by(|a, b| b.0.total_cmp(&a.0));
                let mut v: Vec<String> = ks.into_iter().take(3).map(|x| x.1).collect();
                if let Some((dm, k, _)) = &diagnose {
                    if dm == m && !v.contains(k) { v.insert(0, k.clone()); }
                }
                if !v.is_empty() { targets.insert(m.clone(), v); }
            }
            for (m, ks) in &targets {
                let d = self.diagnose(best_round, ks);
                let text = d.iter().map(|(k, (t, _))| format!("`{k}`:\n{t}")).collect::<Vec<_>>().join("\n");
                if let Some(e) = items.get_mut(m) {
                    *e = format!("{e}\n\nHarness diagnosis (end measurement deep pass, ptxas, disasm; numbers to act on, not to re-measure):\n{text}");
                }
            }
            if self.p(paths::SPEC_DOC).exists() {
                if let Ok(sc) = crate::spec_check::run(self.env, None) {
                    self.event(json!({"spec_check": sc.verdict}));
                    if sc.verdict != "pass" {
                        structural.push(format!("tfa spec check fails on the kept build (a claim's step no longer holds; fix the code or the claim):\n{}", crate::util::clip(sc.text.trim(), 1500)));
                    }
                }
            }
            if !structural.is_empty() {
                let why = crate::gap::why_slow_lines(&gap, &[]);
                if !why.is_empty() && !structural.iter().any(|s| s.contains("- why `")) {
                    structural.push(format!("Measured by the harness:\n{why}"));
                }
                let text = format!("Whole-step findings (the step's shape, not one slot; change your kernel as far as they ask):\n{}", structural.join("\n"));
                for m in &slots {
                    let e = items.entry(m.clone()).or_default();
                    *e = if e.is_empty() { text.clone() } else { format!("{e}\n\n{text}") };
                }
            }
            for r in reverted.iter().chain(note.take().iter()) {
                for v in items.values_mut() { *v = format!("{r}\n{v}"); }
            }
            if self.prog.in_place() {
                items.insert(crate::program::MODULE.into(), self.in_place_item(round, s.step_median_us));
            }
            if items.is_empty() {
                let step = gap["step_us"].as_f64().map(|v| format!("{v:.1}")).unwrap_or_else(|| "-".into());
                let text = format!("The end measurement gives a step of {step} us and no item for this module (.tfa/final/rounds/r{round}/gap.json); time your kernels with kbench, find where the time goes and cut it.");
                for m in &slots {
                    items.insert(m.clone(), text.clone());
                }
            }
            self.event(json!({"route": {"slot": items.keys().collect::<Vec<_>>(), "structural": structural.len()}}));
            let rounds = self.rounds_text();
            let head = format!("\n\nYour build is measured as round {measured_round}: head your SPEC.md ## Rounds entry `### Round {measured_round}`.");
            let items = items.into_iter().map(|(m, v)| (m, v + &head + &rounds)).collect();
            self.speed_repairs(items, cycles)?;
        }
        if let Some((r, _, commit)) = best.clone() {
            let head = git(&self.native(), &["rev-parse", "HEAD"]).unwrap_or_default();
            if head != commit {
                self.restore(r, &commit);
                self.event(json!({"restored_best": r, "commit": commit}));
                let _ = self.build();
            }
            self.publish(r)?;
        }
        if verified_once {
            let g: J = load(&self.p(".tfa/gap.json")).unwrap_or(J::Null);
            let export = self.contract().ok().and_then(|c| c.host_export_bytes_per_step);
            let t = crate::gap::transfer_check(&g, export);
            self.event(json!({"end_check": "host-transfer", "verdict": if t.is_some() { "fail" } else { "pass" }, "host_transfer_bytes_per_step": g["step"]["host_transfer_bytes_per_step"]}));
            if let Some(t) = t {
                self.fail(&format!("end check host-transfer failed: {t}"));
            }
        }
        if self.stub.is_none() && !self.a.cpu && verified_once && !self.prog.in_place() {
            self.stage("end-check")?;
            let job = std::path::absolute(self.p(crate::determinism::JOB_DIR)).map_err(|e| e.to_string())?;
            let mut c = crate::util::command_from(&format!("{} --fta-final", self.run_cmd()), &self.env.project)?;
            c.env("FTA_FINAL_OUT", &job).stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
            {
                let _g = crate::util::gpu_lock();
                c.env("FTA_GPU_LOCK_HELD", "1");
                let _ = c.status();
            }
            let checks = end_checks(self.env);
            for (name, r) in checks {
                let (verdict, text) = r.map(|o| (o.verdict, o.text)).unwrap_or_else(|e| ("fail".into(), e));
                self.event(json!({"end_check": name, "verdict": verdict, "text": crate::util::clip(&text, 400)}));
                if verdict == "fail" {
                    self.fail(&format!("end check {name} failed: {}", crate::util::clip(&text, 200)));
                }
            }
        }
        self.stage("lint")?;
        let la: NativeLintArgs = parse(&[]);
        if let Ok(o) = crate::native_lint::run(self.env, &la) {
            self.event(json!({"lint": o.verdict}));
        }
        if self.stub.is_none() && verified_once && !self.prog.in_place() {
            self.stage("train-eq")?;
            let ta: TrainEqArgs = parse(&["--native-cmd", &format!("{} --fta-train --seed {{seed}} --steps {{steps}} --log-csv {{log}}", self.run_cmd())]);
            if let Ok(o) = crate::train_eq::run(self.env, &ta) {
                self.event(json!({"train_eq": o.verdict}));
            }
        }
        self.stage("report")?;
        let ra: NativeReportArgs = parse(&[]);
        let rep = crate::native_report::run(self.env, &ra)?;
        self.stage("done")?;
        let n_meas = self.state["measurements"].as_array().map(|v| v.len()).unwrap_or(0);
        let unavailable = self.state["agents_unavailable"].as_str().map(|s| format!("\nagents unavailable, flow stopped early: {s}")).unwrap_or_default();
        let failed = self.state["fail"].as_str().map(|f| format!("FAIL {f}\n")).unwrap_or_default();
        let text = format!("{failed}{}{unavailable}\nflow: {} agents, {} measurements, {fix_cycles} fix cycles, {speed_cycles} speed cycles -> {}", rep.text, self.state["agents"].as_array().map(|v| v.len()).unwrap_or(0), n_meas, paths::FLOW);
        let mut data = rep.data.clone();
        data["flow"] = self.state.clone();
        let verdict = if failed.is_empty() { rep.verdict.clone() } else { "fail".to_string() };
        if !failed.is_empty() {
            data["verdict"] = json!("fail");
        }
        Ok(Outcome::new(&verdict, data, text))
    }
}

fn short_num(v: &J) -> String {
    v.as_f64().map(|x| if x.abs() >= 100.0 || x.fract() == 0.0 { format!("{x:.0}") } else { format!("{x:.2}") }).unwrap_or("-".into())
}

pub fn measured_context(project: &Path) -> String {
    let res = if crate::ptxas::stale(project) { Default::default() } else { crate::ptxas::load(project).unwrap_or_default() };
    let gap: J = load(&project.join(".tfa/gap.json")).unwrap_or(J::Null);
    let sol: J = load(&project.join(".tfa/sol.json")).unwrap_or(J::Null);
    let speed: J = load(&project.join(".tfa/baseline/speed.json")).unwrap_or(J::Null);
    if res.is_empty() && gap.is_null() && sol.is_null() {
        return String::new();
    }
    let f = short_num;
    let mut s = String::from("\n## Measured\nThe harness measures after every build. These numbers come from its tools; read them here or in the named files, never recompute or re-measure them by hand.\n");
    let base = speed["step_median_us"].as_f64();
    if let Some(st) = gap["step_us"].as_f64() {
        s += &format!("- step {st:.1} us (end measurement, .tfa/gap.json){}; ideal bound {} us (.tfa/sol.json); global round-trip {} B/step\n",
            base.map(|b| format!(", {:.0}x the reference's {b:.0} us", b / st)).unwrap_or_default(), f(&gap["ideal_us"]), f(&gap["global_roundtrip_bytes_per_step"]));
    } else if let Some(m) = sol["ideal"]["min_step_s"].as_f64() {
        s += &format!("- ideal bound {:.1} us (.tfa/sol.json)\n", m * 1e6);
    }
    let lp = &sol["latency"]["probe"];
    if lp.is_object() {
        s += &format!("- latencies (.tfa/sol.json latency.probe): f32 fma {} ns, f64 fma {} ns, ex2 {} ns, shfl {} ns, shared load {} ns, block barrier {} us, grid sync {} us, graph node {} us, {} SMs\n",
            f(&lp["fma_f32_ns"]), f(&lp["fma_f64_ns"]), f(&lp["ex2_ns"]), f(&lp["shfl_ns"]), f(&lp["lds_ns"]), f(&lp["block_stage_us"]), f(&lp["grid_sync_us"]), f(&lp["graph_node_us"]), f(&lp["sms"]));
    }
    s
}

pub fn kernel_context(project: &Path) -> String {
    let res = if crate::ptxas::stale(project) { Default::default() } else { crate::ptxas::load(project).unwrap_or_default() };
    let gap: J = load(&project.join(".tfa/gap.json")).unwrap_or(J::Null);
    let f = short_num;
    let mut s = String::new();
    let contract = crate::contract_types::Contract::load(&project.join(paths::CONTRACT)).ok();
    let names: Vec<String> = match &contract {
        Some(c) => c.kernels.iter().map(|k| k.name.clone()).collect(),
        None => res.keys().filter(|k| !k.starts_with("fta_") && !k.starts_with("k_")).cloned().collect(),
    };
    for n in names {
        let mut parts = vec![];
        if let Some(r) = res.get(&n) {
            parts.push(format!("{} regs, static smem {} B, spill {}/{} B, stack {} B (ptxas, .tfa/native/resources.json)", r.regs, r.smem_bytes, r.spill_store_bytes, r.spill_load_bytes, r.stack_bytes));
        }
        if let Some(k) = gap["kernels"].as_array().and_then(|a| a.iter().find(|k| k["kernel"].as_str() == Some(n.as_str()))) {
            let st = &k["structure"];
            parts.push(format!("{} us/step, bound {} us, grid {}x{}, waves {}, occupancy {}%, local {} B moved, bank conflicts {}, dram ratio {} (.tfa/gap.json)",
                f(&k["measured_us_per_step"]), f(&k["bound_us"]), f(&st["grid_blocks"]), f(&st["block_threads"]), f(if st["waves"].is_null() { &k["waves"] } else { &st["waves"] }), f(&st["achieved_occupancy_pct"]), f(&st["local_bytes"]), f(&st["shared_bank_conflicts"]), f(&k["dram_ratio"])));
            for ph in k["phases"].as_array().into_iter().flatten() {
                parts.push(format!("phase {} {} us/step", ph["phase"].as_str().unwrap_or("-"), f(&ph["us_per_step"])));
            }
        }
        if !parts.is_empty() {
            s += &format!("- {n}: {}\n", parts.join("; "));
        }
    }
    s
}

pub const DESIGN_START: &str = " The design starts at the ideal bound: the first skeleton is the one that reaches it, the whole step in one kernel with its data in registers and shared memory and every thread of the block busy in every phase (B1-B12), and every later choice improves that skeleton. Before writing the contract, estimate its step from the latencies under ## Measured (.tfa/sol.json latency.probe) and the bounds in .tfa/sol.json: per kernel the larger of bytes over bandwidth, flops over peak, and span (B11) times the measured op latencies, plus barriers and launches; shorten the span until the estimate sits near the ideal bound and well under the target, and write the estimate per kernel with its arithmetic in SPEC.md as a step that reads those files. Design from the reference and this hardware: a design from another project is a source of ideas, never the starting skeleton.";

pub const FIRST_TARGET_X_CPU: f64 = 110.0;
pub const PLAIN_RUNS: usize = 3;
pub const PLAIN_SPREAD_MAX: f64 = 1.10;
const TECHNIQUES_PER_ITEM: usize = 3;
const PLATEAU_ROUNDS: usize = 3;
pub const ROUNDS_PROMPT_CHARS: usize = 12000;
pub const KBENCH_DIR: &str = ".tfa/kbench";
pub const FIRST_TARGET_X_TORCH: f64 = 10.0;

pub fn gpu_basics(root: &Path) -> String {
    let md = std::fs::read_to_string(root.join("skills/training-fast-anything/GLOSSARY.md")).unwrap_or_default();
    let pick = |sec: &str, pre: &str| -> Vec<String> {
        crate::glossary::section(&md, Some(sec)).into_iter().filter(|l| l.starts_with(pre))
            .map(|l| l.split(" Check:").next().unwrap_or(l).trim_start_matches("- ").to_string()).collect()
    };
    let (b, p) = (pick("GPU basics", "- B"), pick("GPU optimization order", "- P"));
    let mut s = String::new();
    if !b.is_empty() {
        s += &format!("GPU basics:\n{}\n\n", b.join("\n"));
    }
    if !p.is_empty() {
        s += &format!("GPU optimization order (work in this order):\n{}\n\n", p.join("\n"));
    }
    s
}

pub fn error_lines(text: &str) -> Vec<String> {
    text.lines().map(|l| l.replace('\\', "/")).filter(|l| {
        let t = l.trim_start();
        t.starts_with("error") || l.contains(": error") || l.contains("error:") || t.starts_with("-->") || cu_path(l)
    }).collect()
}

fn cu_path(l: &str) -> bool {
    l.split(|c: char| c.is_whitespace() || c == '"' || c == '\'' || c == '(').any(|w| w.contains("/kernels/") && w.contains(".cu"))
}

fn names_dir(line: &str, dir: &str) -> bool {
    let d = format!("{}/", dir.trim_matches('/'));
    line.match_indices(&d).any(|(i, _)| i == 0 || !line[..i].ends_with(|c: char| c.is_alphanumeric() || c == '_' || c == '-' || c == '.'))
}

pub fn build_owners(errs: &str, dirs: &[(String, String)]) -> BTreeSet<String> {
    let lines = error_lines(errs);
    dirs.iter().filter(|(_, d)| lines.iter().any(|l| names_dir(l, &d.replace('\\', "/")))).map(|(m, _)| m.clone()).collect()
}

fn run_agent(j: &Job, seq: u64, stub: Option<&Path>, l: &Launch) -> J {
    let t0 = std::time::Instant::now();
    let (root, project) = (&l.root, &l.project);
    let module = if j.role == "planner" { None } else { Some(j.key.clone()) };
    if let Some(dir) = stub {
        let base = dir.join(j.role).join(&j.key);
        let pick = [base.join(format!("r{}", j.round)), base.clone()].into_iter().find(|p| p.is_dir());
        let Some(src) = pick else {
            return json!({"role": j.role, "key": j.key, "round": j.round, "seq": seq, "stub": "none"});
        };
        let n = copy_into(&src, &j.cwd).unwrap_or(0);
        if let Ok(q) = std::fs::read_to_string(src.join("ASK")) {
            let env = Env { project: project.to_path_buf(), root: Some(root.to_path_buf()), json: false };
            let mut sa: SpecAskArgs = parse(&[q.trim()]);
            sa.question = q.trim().into();
            sa.module = module.clone();
            let _ = crate::spec_ask::run(&env, &sa);
        }
        if let Ok(ans) = std::fs::read_to_string(src.join("ANSWER")) {
            let qp = project.join(paths::QUESTIONS);
            let rows = read_jsonl(&qp).unwrap_or_default();
            let done: BTreeSet<String> = rows.iter().filter_map(|r| r["answer_to"].as_str().map(String::from)).collect();
            for r in rows.iter().filter(|r| r["question"].is_string()) {
                let id = r["id"].as_str().unwrap_or("");
                if !done.contains(id) {
                    let _ = crate::util::append_jsonl(&qp, &json!({"answer_to": id, "spec_keys": [], "text": ans.trim()}));
                }
            }
        }
        return json!({"role": j.role, "key": j.key, "round": j.round, "seq": seq, "stub": src.display().to_string(), "files": n});
    }
    let log_dir = project.join(".tfa/agents");
    let _ = std::fs::create_dir_all(&log_dir);
    let log = log_dir.join(format!("{seq:04}_{}_{}_r{}.log", j.role, j.key, j.round));
    let exe_dir = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)).unwrap_or_default();
    let path = std::env::join_paths(std::iter::once(exe_dir).chain(std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()))).unwrap_or_default();
    let mut c = Command::new(crate::util::resolve_prog("claude"));
    c.args(["-p", &j.prompt, "--permission-mode", "bypassPermissions", "--output-format", "json", "--setting-sources", "project", "--strict-mcp-config"]);
    if let Some(s) = &l.settings {
        c.arg("--settings").arg(s);
    }
    if let Some(m) = crate::registry::get().models.get(j.role) {
        c.arg("--model").arg(m);
    }
    c.arg("--add-dir").arg(root).arg("--add-dir").arg(project);
    c.current_dir(&j.cwd).env("FTA_ROLE", j.role).env("FTA_REFERENCE_ROOT", &l.refs).env("CLAUDE_PLUGIN_ROOT", root).env("PATH", path);
    c.env("FTA_GPU_LOCK", std::env::var_os("FTA_GPU_LOCK").map(PathBuf::from).unwrap_or_else(|| project.join(paths::GPU_LOCK)));
    if let Some(a) = &l.archs {
        c.env("FTA_CUDA_ARCHS", a);
    }
    match &module {
        Some(m) => {
            c.env("FTA_MODULE", m).env("CARGO_TARGET_DIR", project.join(".tfa/targets").join(m));
        }
        None => {
            c.env_remove("FTA_MODULE");
        }
    };
    let f = std::fs::File::create(&log);
    if let Ok(f) = f {
        if let Ok(f2) = f.try_clone() {
            c.stdout(f).stderr(f2);
        }
    }
    c.stdin(std::process::Stdio::null());
    let timeout: f64 = std::env::var("FTA_AGENT_TIMEOUT").ok().and_then(|v| v.parse().ok()).unwrap_or(5400.0);
    let code = match c.spawn() {
        Ok(mut ch) => crate::util::wait_timeout(&mut ch, timeout).and_then(|s| s.code()),
        Err(e) => {
            let _ = std::fs::write(&log, format!("cannot start claude: {e}"));
            None
        }
    };
    let raw = std::fs::read_to_string(&log).unwrap_or_default();
    let mut usage = J::Null;
    let mut is_error = false;
    if let Some(v) = raw.lines().rev().find_map(|l| serde_json::from_str::<J>(l.trim()).ok().filter(|v| v["type"] == "result")) {
        is_error = v["is_error"] == json!(true);
        let _ = std::fs::write(&log, v["result"].as_str().unwrap_or(&raw));
        let u = &v["usage"];
        let n = |k: &str| u[k].as_u64().unwrap_or(0);
        usage = json!({"input": n("input_tokens"), "output": n("output_tokens"), "cache_read": n("cache_read_input_tokens"), "cache_write": n("cache_creation_input_tokens"),
            "total": n("input_tokens") + n("output_tokens") + n("cache_read_input_tokens") + n("cache_creation_input_tokens"), "cost_usd": v["total_cost_usd"], "turns": v["num_turns"]});
    }
    let text = std::fs::read_to_string(&log).unwrap_or_default();
    let un = if code == Some(0) { None } else { unavailable(&text, is_error) };
    json!({"role": j.role, "key": j.key, "round": j.round, "seq": seq, "exit": code, "secs": t0.elapsed().as_secs(), "log": log.display().to_string(), "log_bytes": text.trim().len(), "tokens": usage, "unavailable": un})
}

pub fn run(env: &Env, a: &GoNativeArgs) -> Res<Outcome> {
    let root = env.plugin_root()?;
    let stub = a.agents.strip_prefix("stub:").map(|d| env.path(d));
    if stub.is_none() && a.agents != "claude" {
        return Ok(Outcome::fail(&format!("--agents {}: expected claude or stub:<dir>", a.agents), "tfa go --agents claude"));
    }
    let _ = crate::bootstrap::bootstrap(&env.project);
    let lock = std::path::absolute(env.path(paths::GPU_LOCK)).unwrap_or(env.path(paths::GPU_LOCK));
    let _ = std::fs::remove_dir_all(&lock);
    if std::env::var_os("FTA_GPU_LOCK").is_none_or(|v| v.is_empty()) {
        std::env::set_var("FTA_GPU_LOCK", &lock);
    }
    let prev: J = load(&env.path(paths::FLOW)).unwrap_or(J::Null);
    let state = json!({
        "flow": "native", "started": crate::util::now(), "agents_mode": a.agents, "entry": a.entry.clone().or_else(|| prev["entry"].as_str().map(String::from)),
        "stage": "start", "measurements": [], "agents": [], "events": [], "questions_routed": prev["questions_routed"].clone().as_array().cloned().unwrap_or_default(),
        "best": if prev["best"]["commit"].is_string() && env.path(&format!(".tfa/final/rounds/r{}/speed.json", prev["best"]["round"].as_u64().unwrap_or(0))).exists() { prev["best"].clone() } else { J::Null },
    });
    let prog = crate::program::Program::load(&env.project);
    let mut f = Flow { env, a, root, state, stub, noisy: false, prog };
    f.save()?;
    f.go()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backslash_nvcc_error_routes_to_its_module() {
        let dirs = vec![("sim".to_string(), "sim".to_string()), ("algo".to_string(), "algo/".to_string())];
        let errs = "warning: fta-gen@0.1.0: C:\\p\\native\\sim\\kernels\\sim_step.cu(42): error: expected a \";\"\nerror: failed to run custom build command";
        assert_eq!(build_owners(errs, &dirs), ["sim".to_string()].into());
        let rel = "  sim/kernels/sim_step.cu(7): warning: unused\n  something else";
        assert_eq!(build_owners(rel, &dirs), ["sim".to_string()].into());
        assert!(build_owners("error: linker failed in fta-sim/x.rs", &dirs).is_empty());
    }

    #[test]
    fn unavailable_matches_cli_errors_only() {
        assert!(unavailable("Claude AI usage limit reached|1700000000", true).is_some());
        assert!(unavailable("Invalid API key · Please run /login", false).is_some());
        assert!(unavailable("error: register limit exceeded in kernel", false).is_none());
    }
}
