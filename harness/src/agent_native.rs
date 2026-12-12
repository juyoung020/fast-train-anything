//! `tfa go --flow native` — Task H1: the whole native rebuild without a human.
//!
//! 0 doctor → 1 baseline (the one start measurement; reused when `.tfa/baseline` is complete) →
//! 2 sol → 3 planner writes `native/contract.yaml` → `tfa contract check` (planner retries on failure) →
//! sol again (design bound) → 4 `tfa native new --worktrees` → 5 workers fill slots in parallel (one per
//! module with slots, cwd = its worktree; spec questions go to the planner and the answer back to the
//! asker) → 6 merge + `cargo build --release` → 7 `tfa verify` (gate; progress read from
//! `native/status.json` only) → repair loop (failing modules → repair agents; failures outside slot
//! modules → `tfa bisect --modules all`, then repair or planner) → end measurement (fta-prof, once per
//! passing build) → `tfa card audit` (`slot` items → repair agent of the owning module, `structural`
//! items → planner re-splits the contract, `tfa native new --force` keeps surviving slot bodies) →
//! re-verify, re-measure; the fastest passing build is kept → lint → train-eq (background) → report.
//!
//! Decisions use only `native/status.json` and `.tfa/audit.json` (R11). State: `.tfa/flow.json`.
//! Agents: `--agents claude` runs `claude -p` per role (brief = `agents/<role>.md`, env `FTA_ROLE`,
//! `FTA_MODULE`, `FTA_REFERENCE_ROOT`, hooks from `.tfa/agents/settings.json`); `--agents stub:<dir>`
//! copies `<dir>/<role>/<key>[/r<round>]/**` into the agent's cwd instead (a file `ASK` in it is asked
//! with `tfa spec ask`). Test/CI overrides: `FTA_FLOW_RUN` (native command line), `FTA_FLOW_BUILD`
//! (build command, empty = skip), `FTA_FLOW_LAYERS` (verify layers), `FTA_AGENT_TIMEOUT` (s).
use crate::audit_types::{Audit, AuditVerdict};
use crate::native_cli::{paths, BisectArgs, CardAuditArgs, ContractCheckArgs, Env, GoNativeArgs, NativeLintArgs, NativeNewArgs, NativeReportArgs, SolArgs, SpecAskArgs, TrainEqArgs, VerifyArgs, BaselineArgs};
use crate::result_types::{load, save, Speed};
use crate::status_types::Status;
use crate::unit::Outcome;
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
    /// module (worker/repair) or task name (planner: plan | answer | replan)
    key: String,
    cwd: PathBuf,
    prompt: String,
    round: usize,
}

struct Flow<'a> {
    env: &'a Env,
    a: &'a GoNativeArgs,
    root: PathBuf,
    state: J,
    stub: Option<PathBuf>,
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
    fn native(&self) -> PathBuf {
        self.p(paths::NATIVE)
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
        Status::load(&self.p(paths::STATUS)).ok()
    }
    fn contract(&self) -> Res<crate::contract_types::Contract> {
        crate::contract_types::Contract::load(&self.p(paths::CONTRACT))
    }
    fn slot_modules(&self) -> Vec<String> {
        self.contract().map(|c| crate::codegen::slot_modules(&c)).unwrap_or_default()
    }

    /// Native command line (verify, measurement): override, else the built binary, else the wrapper.
    fn run_cmd(&self) -> String {
        if let Ok(r) = std::env::var("FTA_FLOW_RUN") {
            if !r.trim().is_empty() {
                return r;
            }
        }
        let exe = self.native().join("target").join("release").join(exe_name("fta-app"));
        if exe.exists() {
            return format!("\"{}\"", exe.display());
        }
        format!("\"{}\"", self.native().join(if cfg!(windows) { "run.cmd" } else { "run" }).display())
    }

    // ------------------------------------------------------------------ agents
    fn reference_roots(&self) -> String {
        // in-place reference: every top-level entry of the project except our own outputs
        let mut v = vec![];
        if let Ok(rd) = std::fs::read_dir(&self.env.project) {
            for e in rd.flatten() {
                let n = e.file_name().to_string_lossy().to_string();
                if [".tfa", "native", ".git", ".gpu-lock"].contains(&n.as_str()) {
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
        let mut s = format!(
            "You are the {role} of a training-fast-anything native rebuild (no human in the loop: never ask questions, decide).\n\
             Read your brief first: {}\nAlso: {} and {}.\n\
             Project (holds .tfa/ and native/): {}\nPlugin root (ontology, fta-core, skills): {}\n\
             `tfa` is on PATH. Paths in the brief like `../spec.md` are relative to the brief.\n",
            self.brief(role).display(),
            self.root.join("skills/training-fast-anything/interfaces.md").display(),
            self.root.join("skills/training-fast-anything/contract.md").display(),
            project.display(),
            self.root.display()
        );
        if !self.root.join("examples/cartpole-native").exists() {
            s.push_str("Note: examples/cartpole-native/ does not exist yet; skip references to it.\n");
        }
        if let Some(m) = module {
            if self.a.max_repairs == 0 {
                s.push_str(&format!("Your module: {m}. Work only in your current directory (your worktree of the native repo); edit only files your module owns.\n\
                    Design once: write the code from the spec, the recorded truth and the bounds; do not build, run tests, run `tfa verify`, time or profile anything. \
                    The harness builds, verifies and measures once at the end.\n"));
            } else {
                s.push_str(&format!("Your module: {m}. Work only in your current directory (your worktree of the native repo); edit only files your module owns.\n\
                Check yourself with: tfa --project \"{}\" verify --layers L1 --fast --module {m} --run \"{w}/{}\" --in-dir \"{w}/verify_in\" --out-dir \"{w}/verify_out\" --status \"{w}/status.json\" --out \"{w}/verify.json\" (add --stage the first time; all paths absolute, because tfa resolves relative paths against the project, not this dir). GPU runs serialize themselves.\n",
                project.display(), if cfg!(windows) { "run.cmd" } else { "run" }, w = std::path::absolute(self.wt(m)).unwrap_or(self.wt(m)).display()));
            }
        }
        s.push_str("\n## Task\n");
        s.push_str(task);
        s
    }

    fn dispatch(&mut self, jobs: Vec<Job>) -> Res<Vec<J>> {
        if jobs.is_empty() || !self.state["agents_unavailable"].is_null() {
            return Ok(vec![]);
        }
        let settings = if self.stub.is_none() { Some(self.settings()?) } else { None };
        let refs = self.reference_roots();
        let par = self.a.max_parallel.max(1);
        let mut results = vec![];
        for chunk in jobs.chunks(par) {
            let handles: Vec<_> = chunk
                .iter()
                .cloned()
                .map(|j| {
                    let stub = self.stub.clone();
                    let settings = settings.clone();
                    let refs = refs.clone();
                    let root = self.root.clone();
                    let project = std::path::absolute(&self.env.project).unwrap_or(self.env.project.clone());
                    std::thread::spawn(move || run_agent(&j, stub.as_deref(), settings.as_deref(), &refs, &root, &project))
                })
                .collect();
            for h in handles {
                let r = h.join().map_err(|_| "agent thread panicked".to_string())?;
                results.push(r);
            }
        }
        // agent service unavailable (usage limit, auth): stop dispatching, finish with what exists
        for r in &results {
            let log = r["log"].as_str().and_then(|l| std::fs::read_to_string(l).ok()).unwrap_or_default();
            if r["exit"] != json!(0) && r["stub"].is_null() && (log.contains("hit your") || log.contains("limit") && log.len() < 400 || log.contains("Invalid API key") || log.contains("cannot start claude")) {
                self.state["agents_unavailable"] = json!(log.trim());
            }
        }
        for r in &results {
            self.event(json!({"agent": r}));
            self.state["agents"].as_array_mut().unwrap().push(r.clone());
        }
        self.save()?;
        Ok(results)
    }

    // ------------------------------------------------------------------ steps
    fn baseline(&mut self) -> Res<Option<Outcome>> {
        self.stage("baseline")?;
        let b = self.p(paths::BASELINE);
        let complete = [paths::SPEC, paths::SPEED, paths::HORIZON].iter().all(|f| self.p(f).exists()) && b.join("truth").join("DONE").exists();
        if complete {
            let s: Speed = load(&self.p(paths::SPEED))?;
            self.state["measurements"].as_array_mut().unwrap().push(json!({"kind": "baseline", "reused": true, "env_steps_per_s": s.env_steps_per_s, "step_us": s.step_median_us, "prof": paths::BASELINE_PROF}));
            return Ok(None);
        }
        let entry = self.a.entry.clone().or_else(|| self.state["entry"].as_str().map(String::from));
        let Some(entry) = entry else {
            return Ok(Some(Outcome::fail("no baseline and no --entry", "tfa go --flow native --entry \"python train.py ...\"")));
        };
        self.state["entry"] = json!(entry);
        let mut ba: BaselineArgs = parse(&["--entry", &entry]);
        ba.entry = entry.clone();
        let o = {
            let _g = crate::util::gpu_lock();
            crate::baseline::run(self.env, &ba)?
        };
        let s: Option<Speed> = load(&self.p(paths::SPEED)).ok();
        self.state["measurements"].as_array_mut().unwrap().push(json!({"kind": "baseline", "reused": false, "env_steps_per_s": s.as_ref().map(|s| s.env_steps_per_s), "step_us": s.as_ref().map(|s| s.step_median_us), "prof": paths::BASELINE_PROF}));
        if o.verdict != "pass" {
            return Ok(Some(o));
        }
        Ok(None)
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
        let o = crate::contract_check::run(self.env, &ca)?;
        Ok((o.verdict == "pass", o.text))
    }

    /// Planner until `tfa contract check` passes (3 tries).
    fn plan(&mut self, task_key: &str, task: String) -> Res<bool> {
        let mut extra = String::new();
        for round in 0..3 {
            let t = format!("{task}{extra}");
            let job = Job { role: "planner", key: task_key.into(), cwd: self.env.project.clone(), prompt: self.prompt("planner", None, &t), round };
            self.dispatch(vec![job])?;
            let (ok, text) = self.check_contract()?;
            if ok {
                return Ok(true);
            }
            extra = format!("\n\nThe previous attempt failed `tfa contract check`:\n{text}\nFix native/contract.yaml.");
        }
        Ok(false)
    }

    fn native_new(&mut self, force: bool) -> Res<Outcome> {
        let mut argv = vec!["--worktrees"];
        if force {
            argv.push("--force");
        }
        let na: NativeNewArgs = parse(&argv);
        let o = crate::native_new::run(self.env, &na)?;
        self.event(json!({"native_new": o.verdict, "force": force}));
        Ok(o)
    }

    fn wt(&self, m: &str) -> PathBuf {
        self.p(paths::WORKTREES).join(m)
    }

    /// Bring a module's worktree up to the merged native main (fast-forward or merge).
    fn sync_wt(&self, m: &str) -> Res {
        let wt = self.wt(m);
        if !wt.exists() {
            git(&self.native(), &["worktree", "add", "-q", "-B", &format!("wt/{m}"), &wt.to_string_lossy(), "main"])?;
            return Ok(());
        }
        let _ = git(&wt, &["checkout", "-q", "--", "status.json"]);
        git(&wt, &["merge", "-q", "--no-edit", "main"]).map(|_| ())
    }

    fn wt_has_work(&self, m: &str) -> bool {
        let wt = self.wt(m);
        if !wt.exists() {
            return false;
        }
        let ahead = git(&wt, &["rev-list", "--count", "main..HEAD"]).map(|n| n.trim() != "0").unwrap_or(false);
        let dirty = git(&wt, &["status", "--porcelain", "--untracked-files=no"]).map(|o| o.lines().any(|l| !l.ends_with("status.json"))).unwrap_or(false);
        ahead || dirty
    }

    fn commit_wt(&self, m: &str, msg: &str) -> Res<bool> {
        let wt = self.wt(m);
        if !wt.exists() {
            return Ok(false);
        }
        let _ = git(&wt, &["checkout", "-q", "--", "status.json"]);
        git(&wt, &["add", "-A", "--", "."])?;
        // tfa verify's own outputs never travel with the module's work
        let _ = git(&wt, &["reset", "-q", "--", "status.json", "verify.json", "verify_in", "verify_out", "Cargo.lock"]);
        if git(&wt, &["diff", "--cached", "--quiet"]).is_ok() {
            return Ok(false);
        }
        git(&wt, &["-c", "user.name=tfa", "-c", "user.email=tfa@local", "commit", "-q", "-m", msg])?;
        Ok(true)
    }

    fn merge_all(&mut self) -> Res {
        let native = self.native();
        for m in self.slot_modules() {
            self.commit_wt(&m, &format!("{m}: agent work"))?;
            if let Err(e) = git(&native, &["-c", "user.name=tfa", "-c", "user.email=tfa@local", "merge", "-q", "--no-edit", &format!("wt/{m}")]) {
                let _ = git(&native, &["merge", "--abort"]);
                self.event(json!({"merge_conflict": m, "error": e}));
            }
        }
        self.save()
    }

    fn build(&mut self) -> Res<(bool, String)> {
        let cmd = std::env::var("FTA_FLOW_BUILD").unwrap_or_else(|_| "cargo build --release".into());
        if cmd.trim().is_empty() {
            return Ok((true, String::new()));
        }
        let mut c = crate::util::command_from(&cmd, &self.native())?;
        // run_cmd looks for native/target/release: an inherited CARGO_TARGET_DIR must not move it
        c.env("CARGO_TARGET_DIR", self.native().join("target"));
        if self.a.cpu {
            c.env("FTA_NO_CUDA", "1");
        }
        let o = c.output().map_err(|e| format!("{cmd}: {e}"))?;
        let text = format!("{}\n{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
        let errs: Vec<&str> = text.lines().filter(|l| l.starts_with("error") || l.contains(": error") || l.trim_start().starts_with("-->")).take(12).collect();
        self.event(json!({"build": o.status.success()}));
        Ok((o.status.success(), errs.join("\n")))
    }

    fn verify(&mut self) -> Res<Status> {
        self.stage("verify")?;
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
        // R11: the decision is status.json's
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
        let rel = format!(".tfa/final/rounds/r{round}/prof");
        let dir = std::path::absolute(self.p(&rel)).map_err(|e| e.to_string())?;
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let eps = load::<Speed>(&self.p(paths::SPEED)).map(|s| s.env_per_step).unwrap_or(1);
        let mut c = if fp.extension().is_some_and(|e| e == "py") {
            let mut c = Command::new(crate::util::resolve_prog(&crate::baseline::python(None)));
            c.arg(&fp);
            c
        } else {
            Command::new(&fp)
        };
        let contract = std::path::absolute(self.p(paths::CONTRACT)).map_err(|e| e.to_string())?;
        c.args(["--json", "run", "--out"]).arg(&dir).args(["--budget", "60", "--contract"]).arg(&contract)
            .args(["--mode", if self.a.cpu { "trace" } else { "deep" }, "--top-k", "3", "--env-per-step", &eps.to_string(), "--"]);
        c.args(shell_split(&self.run_cmd())).arg("--fta-final").current_dir(&self.env.project);
        if self.a.cpu {
            c.env("FTA_DEVICE", "cpu");
        }
        let o = {
            let _g = crate::util::gpu_lock();
            c.output().map_err(|e| format!("{}: {e}", fp.display()))?
        };
        let summary: J = std::fs::read_to_string(dir.join("summary.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(J::Null);
        let commit = git(&self.native(), &["rev-parse", "HEAD"]).unwrap_or_default();
        if summary.is_null() {
            self.event(json!({"measure_error": String::from_utf8_lossy(&o.stderr).lines().rev().take(8).collect::<Vec<_>>()}));
            self.state["measurements"].as_array_mut().unwrap().push(json!({"kind": "final", "round": round, "ok": false, "commit": commit}));
            self.save()?;
            return Ok(None);
        }
        let mut speed = crate::baseline::speed_from(&summary, eps, &rel);
        // the native runner times its own measured phase (graph launches of whole training steps, synced):
        // `fta-final: N steps in X ms`. fta-prof infers the step from a kernel period when it finds no
        // `fta_step` range, which can pick a sub-loop of the step; the runner's count is the step.
        let log = std::fs::read_to_string(dir.join("target.log")).unwrap_or_default();
        if let Some((n, ms)) = log.lines().filter_map(|l| {
            let r = l.strip_prefix("fta-final: ")?;
            let (n, rest) = r.split_once(" steps in ")?;
            let (ms, _) = rest.split_once(" ms")?;
            Some((n.trim().parse::<f64>().ok()?, ms.trim().parse::<f64>().ok()?))
        }).last() {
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

    /// Publish round `r`'s measurement as the end measurement (`.tfa/final/{prof,speed.json}`).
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

    // ------------------------------------------------------------------ fill + questions
    fn workers(&mut self, modules: &[String], round: usize, why: &str) -> Res {
        let mut jobs = vec![];
        for m in modules {
            self.sync_wt(m)?;
            let task = format!("Fill every kernel slot of module `{m}` (contract `modules.{m}.slots`) so its L1 cases pass at full problem size.{why}");
            jobs.push(Job { role: "worker", key: m.clone(), cwd: self.wt(m), prompt: self.prompt("worker", Some(m), &task), round });
        }
        self.dispatch(jobs)?;
        self.questions(round)
    }

    /// Open questions → planner (answers in spec.yaml + questions.jsonl) → re-dispatch the asking workers.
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
                let task = format!("Your spec question was answered in .tfa/baseline/spec.yaml:\n{}\nContinue filling module `{m}` until its L1 cases pass.", ask[m].join("\n"));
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
            let task = format!("Repair item for module `{m}` (round {round}):\n{item}\nThe numbers above are the harness's measurement; do not measure or read profiler output. Inputs for verify failures: .tfa/verify.json, .tfa/bisect.json. If the cause is structural (needs a different kernel split, buffer or stream), write it to .tfa/replan/{m}.md and stop: the planner re-splits the contract.");
            jobs.push(Job { role: "repair", key: m.clone(), cwd: self.wt(&m), prompt: self.prompt("repair", Some(&m), &task), round });
        }
        self.dispatch(jobs)?;
        Ok(())
    }

    fn replan(&mut self, why: &str, round: usize) -> Res<bool> {
        self.stage("replan")?;
        let task = format!("Re-split the contract (round {round}). The gap is structural, not inside one slot:\n{why}\n\
            Change native/contract.yaml (fuse or split kernels, change buffers, layouts, streams, setup) so the gap closes and the step moves fewer bytes and launches fewer passes; keep kernel names that survive so their slot bodies carry over. \
            The flow then runs `tfa native new --force` and re-verifies. Do not edit slot files.");
        if !self.plan("replan", task)? {
            return Ok(false);
        }
        self.sol()?;
        let _ = git(&self.native(), &["checkout", "-q", "--", "status.json"]);
        let o = self.native_new(true)?;
        if o.verdict != "pass" {
            return Ok(false);
        }
        let _ = std::fs::remove_dir_all(self.p(".tfa/replan"));
        let mods = self.slot_modules();
        self.workers(&mods, round, " The contract was re-split: slots of kernels that survived keep their bodies; new or changed kernels are empty.")?;
        Ok(true)
    }

    fn go(&mut self) -> Res<Outcome> {
        // 0 doctor
        self.stage("doctor")?;
        if self.stub.is_none() && crate::util::which("claude").is_none() {
            return Ok(Outcome::fail("claude not on PATH", "install Claude Code, or --agents stub:<dir>"));
        }
        // 1 baseline, 2 sol
        if let Some(o) = self.baseline()? {
            self.save()?;
            return Ok(o);
        }
        self.stage("sol")?;
        self.sol()?;
        // 3 plan
        self.stage("plan")?;
        let generated = self.native().join("Cargo.toml").exists();
        let (cok, ctext) = if self.p(paths::CONTRACT).exists() { self.check_contract()? } else { (false, String::new()) };
        if generated && !cok {
            // resume after the contract rules grew: fix the existing contract, regenerate (--force keeps
            // slot bodies of surviving kernels), workers fill what changed
            if !self.replan(&format!("`tfa contract check` fails on the existing native/contract.yaml:\n{ctext}"), 0)? {
                self.save()?;
                return Ok(Outcome::fail("planner: contract check never passed", "see .tfa/flow.json and tfa contract check"));
            }
        } else if !cok {
            let task = "Write native/contract.yaml for a new, fast native program computing what .tfa/baseline/spec.yaml records. \
                Include an L3 statistics buffer (`truth: l3/<name>` for every name in .tfa/baseline/truth/l3.safetensors, with a count buffer `<buffer>_n`) so L3 can be verified, and a `setup:` list plus `truth:`/`init:` for every persistent buffer so training starts from the reference's initial state (see contract.md, rule initial-state). \
                Design it new for this hardware and the lower bounds in .tfa/sol.json; do not copy a contract from harness/tests/fixtures or another project (one kernel per reference function is a smell). \
                Do not run `tfa native new` (the flow does).".to_string();
            if !self.plan("plan", task)? {
                self.save()?;
                return Ok(Outcome::fail("planner: contract check never passed", "see .tfa/flow.json and tfa contract check"));
            }
        }
        self.sol()?;
        // 4 generate
        self.stage("generate")?;
        if !self.native().join("Cargo.toml").exists() {
            let o = self.native_new(false)?;
            if o.verdict != "pass" {
                self.save()?;
                return Ok(o);
            }
        }
        // 5 fill
        self.stage("fill")?;
        let todo: Vec<String> = {
            let st = self.status().unwrap_or(Status { modules: Default::default(), written_by: String::new(), at: 0 });
            let bad = Self::failing_modules(&st);
            self.slot_modules().into_iter().filter(|m| bad.contains_key(m) || !st.modules.contains_key(m)).collect()
        };
        // resume: a module whose worktree already carries agent work (committed or not) goes
        // straight to merge/verify; the repair loop sends it back if it still fails
        let todo: Vec<String> = todo.into_iter().filter(|m| !self.wt_has_work(m)).collect();
        self.workers(&todo, 0, "")?;

        // 6–8 merge, build, verify, measure, audit, repair
        let mut best: Option<(usize, f64, String)> = self.state["best"]["commit"].as_str().map(|c| {
            (self.state["best"]["round"].as_u64().unwrap_or(0) as usize, self.state["best"]["env_steps_per_s"].as_f64().unwrap_or(0.0), c.to_string())
        }); // round, env-steps/s, commit
        let mut verified_once = false;
        let mut cycles = 0usize;
        let max = self.a.max_repairs;
        // round numbers continue after earlier runs' (their measurements stay comparable)
        let mut measured_round = if best.is_some() {
            std::fs::read_dir(self.p(".tfa/final/rounds")).into_iter().flatten().flatten()
                .filter_map(|e| e.file_name().to_str()?.strip_prefix('r')?.parse::<usize>().ok()).max().map(|n| n + 1).unwrap_or(0)
        } else { 0 };
        loop {
            self.stage("merge")?;
            self.merge_all()?;
            self.stage("build")?;
            let (built, errs) = self.build()?;
            if !built {
                // one compile-fix pass even in design-once mode (only the compiler's first error lines)
                if cycles >= max.max(1) || !self.state["agents_unavailable"].is_null() {
                    break;
                }
                cycles += 1;
                let owners: BTreeMap<String, String> = self.slot_modules().into_iter()
                    .filter(|m| self.contract().ok().and_then(|c| c.modules.get(m).map(|d| errs.contains(d.dir.trim_end_matches('/')))).unwrap_or(false))
                    .map(|m| (m, format!("cargo build --release fails:\n{errs}"))).collect();
                if owners.is_empty() {
                    self.replan(&format!("the generated project does not build:\n{errs}"), cycles)?;
                } else {
                    self.repairs(owners, cycles)?;
                }
                continue;
            }
            let st = self.verify()?;
            if !st.all_pass() || st.modules.is_empty() {
                if cycles >= max || !self.state["agents_unavailable"].is_null() {
                    break;
                }
                cycles += 1;
                let bad = Self::failing_modules(&st);
                let slots = self.slot_modules();
                let mut items: BTreeMap<String, String> = bad.iter().filter(|(m, _)| slots.contains(m)).map(|(m, v)| (m.clone(), format!("tfa verify failures:\n{}", v.join("\n")))).collect();
                let outside: Vec<String> = bad.keys().filter(|m| !slots.contains(m)).cloned().collect();
                if !outside.is_empty() {
                    // L2/L3 or runner failures: localize by oracle mixing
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
                        self.replan(&format!("verify fails outside slot modules and bisect names no slot module:\n{why}"), cycles)?;
                        continue;
                    }
                }
                self.stage("repair")?;
                self.repairs(items, cycles)?;
                if self.p(".tfa/replan").exists() {
                    let why = std::fs::read_dir(self.p(".tfa/replan")).into_iter().flatten().flatten().map(|e| std::fs::read_to_string(e.path()).unwrap_or_default()).collect::<Vec<_>>().join("\n");
                    self.merge_all()?;
                    self.replan(&why, cycles)?;
                }
                continue;
            }
            verified_once = true;
            // commit the verified build (status.json included) so it can be restored
            let native = self.native();
            let _ = git(&native, &["add", "-A", "--", "."]);
            let _ = git(&native, &["-c", "user.name=tfa", "-c", "user.email=tfa@local", "commit", "-q", "-m", &format!("verified build, round {measured_round}")]);
            let round = measured_round;
            measured_round += 1;
            let sp = self.measure(round)?;
            let commit = git(&native, &["rev-parse", "HEAD"]).unwrap_or_default();
            let mut reverted: Option<String> = None;
            if let Some(s) = &sp {
                let rd = self.p(&format!(".tfa/final/rounds/r{round}"));
                match crate::gap::write(&self.env.project, &rd.join("prof"), s.step_median_us, &rd.join("gap.json")) {
                    Ok(g) => self.event(json!({"gap": {"round": round, "step_us": g["step_us"], "design_us": g["design_us"], "x_over_design": g["x_over_design"], "kernel_sum_us": g["kernel_sum_us"], "idle_us": g["idle_us"]}})),
                    Err(e) => self.event(json!({"gap_error": e})),
                }
                // keep only verified improvements: a round must beat the best by more than noise (2 %)
                if best.as_ref().map(|b| s.env_steps_per_s > b.1 * 1.02).unwrap_or(true) {
                    best = Some((round, s.env_steps_per_s, commit.clone()));
                    self.publish(round)?;
                } else if let Some(b) = &best {
                    reverted = Some(format!("Round {round} ({:.0} env-steps/s) was not faster than the best verified build (round {}, {:.0} env-steps/s) and was reverted; do not repeat that change.", s.env_steps_per_s, b.0, b.1));
                    let _ = git(&native, &["reset", "-q", "--hard", &b.2]);
                    for m in self.slot_modules() {
                        let wt = self.wt(&m);
                        if wt.exists() { let _ = git(&wt, &["reset", "-q", "--hard", &b.2]); }
                    }
                    self.event(json!({"reverted_round": round, "to_round": b.0, "commit": b.2}));
                }
            }
            // the gap the next repair works on is the best verified build's
            if let Some(b) = &best {
                let _ = std::fs::copy(self.p(&format!(".tfa/final/rounds/r{}/gap.json", b.0)), self.p(".tfa/gap.json"));
            }
            self.state["best"] = json!(best.as_ref().map(|b| json!({"round": b.0, "env_steps_per_s": b.1, "commit": b.2})));
            self.save()?;
            // audit the measurement just taken
            let au = if sp.is_some() {
                let keep = self.p(paths::FINAL_PROF);
                let tmp_best = best.clone();
                // audit reads .tfa/final/prof: point it at this round
                let _ = std::fs::remove_dir_all(&keep);
                std::fs::create_dir_all(&keep).map_err(|e| e.to_string())?;
                copy_into(&self.p(&format!(".tfa/final/rounds/r{round}/prof")), &keep)?;
                let au = self.audit()?;
                let _ = std::fs::copy(self.p(paths::AUDIT), self.p(&format!(".tfa/final/rounds/r{round}/audit.json")));
                if let Some(b) = tmp_best {
                    self.publish(b.0)?;
                }
                au
            } else {
                Audit { verdict: AuditVerdict::Clean, items: Default::default(), sol_table: vec![] }
            };
            let gap: J = load(&self.p(".tfa/gap.json")).unwrap_or(J::Null);
            let gap_items = crate::gap::items(&gap);
            // verified and measured: speed repairs only when asked for (--speed-repairs)
            // calibrate the cost model from predicted vs measured (machine only, no agent reads it)
            if let Some(b) = &best {
                match crate::gap::calibrate(&self.env.project, &self.p(&format!(".tfa/final/rounds/r{}/gap.json", b.0))) {
                    Ok(c) => self.event(json!({"calibration": c["summary"]})),
                    Err(e) => self.event(json!({"calibration_error": e})),
                }
            }
            if (au.verdict == AuditVerdict::Clean && gap_items.is_empty()) || cycles >= max || measured_round > self.a.speed_repairs || !self.state["agents_unavailable"].is_null() {
                break;
            }
            cycles += 1;
            self.stage("repair")?;
            // profiler step findings (gpu-idle, lock waits) go to the planner only when the measured gap
            // confirms step-level overhead; otherwise they are profiler noise and the kernels are the gap
            let step_overhead = gap.is_null() || gap["step"]["classes"].as_array().is_some_and(|a| !a.is_empty());
            let structural: Vec<String> = au.structural().iter().filter(|_| step_overhead).map(|i| format!("{} {} {:.1}% {}: {}", i.module, i.finding, i.severity * 100.0, i.kernel.as_deref().unwrap_or("-"), i.evidence)).collect();
            let slots = self.slot_modules();
            let mut items: BTreeMap<String, String> = BTreeMap::new();
            for (m, v) in &au.items {
                let s: Vec<String> = v.iter().filter(|i| i.level != "structural").map(|i| format!("- {} {} {:.0}% of step: {}", i.kernel.as_deref().unwrap_or("-"), i.finding, i.severity * 100.0, crate::util::clip(&i.evidence, 160))).collect();
                if !s.is_empty() && slots.contains(m) {
                    items.insert(m.clone(), format!("audit items (bottlenecks of the end measurement; take the kernel below its lower bounds):\n{}", s.join("\n")));
                }
            }
            // measured gap vs the design bound, per kernel: the primary repair target
            let mut structural = structural;
            for (m, g) in &gap_items {
                if slots.contains(m) {
                    let e = items.entry(m.clone()).or_default();
                    *e = if e.is_empty() { g.clone() } else { format!("{g}\n\nAlso from the profiler audit:\n{e}") };
                } else {
                    structural.push(format!("gap outside slot modules ({m}):\n{g}"));
                }
            }
            if let Some(r) = &reverted {
                for v in items.values_mut() { *v = format!("{r}\n{v}"); }
            }
            self.event(json!({"route": {"slot": items.keys().collect::<Vec<_>>(), "structural": structural.len()}}));
            if !structural.is_empty() {
                self.replan(&structural.join("\n"), cycles)?;
            }
            if !items.is_empty() {
                self.repairs(items, cycles)?;
            }
            if self.p(".tfa/replan").exists() {
                let why = std::fs::read_dir(self.p(".tfa/replan")).into_iter().flatten().flatten().map(|e| std::fs::read_to_string(e.path()).unwrap_or_default()).collect::<Vec<_>>().join("\n");
                self.merge_all()?;
                self.replan(&why, cycles)?;
            }
        }
        // keep the fastest passing build
        if let Some((r, _, commit)) = &best {
            let native = self.native();
            let head = git(&native, &["rev-parse", "HEAD"]).unwrap_or_default();
            if &head != commit {
                let _ = git(&native, &["reset", "-q", "--hard", commit]);
                // worktrees too, or the next run merges the slower work straight back
                for m in self.slot_modules() {
                    let wt = self.wt(&m);
                    if wt.exists() { let _ = git(&wt, &["reset", "-q", "--hard", commit]); }
                }
                self.event(json!({"restored_best": r, "commit": commit}));
                let _ = self.build();
            }
            self.publish(*r)?;
        }
        self.stage("lint")?;
        let la: NativeLintArgs = parse(&[]);
        if let Ok(o) = crate::native_lint::run(self.env, &la) {
            self.event(json!({"lint": o.verdict}));
        }
        if self.stub.is_none() && verified_once {
            self.stage("train-eq")?;
            let ta: TrainEqArgs = parse(&["--background", "--native-cmd", &format!("{} --fta-train --seed {{seed}} --samples {{samples}} --log-csv {{log}}", self.run_cmd())]);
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
        let text = format!("{}{unavailable}\nflow: {} agents, {} measurements, {} repair cycles -> {}", rep.text, self.state["agents"].as_array().map(|v| v.len()).unwrap_or(0), n_meas, cycles, paths::FLOW);
        let mut data = rep.data.clone();
        data["flow"] = self.state.clone();
        Ok(Outcome::new(&rep.verdict, data, text))
    }
}

/// One agent run (thread body): stub copy or `claude -p`.
fn run_agent(j: &Job, stub: Option<&Path>, settings: Option<&Path>, refs: &str, root: &Path, project: &Path) -> J {
    let t0 = std::time::Instant::now();
    let module = if j.role == "planner" { None } else { Some(j.key.clone()) };
    if let Some(dir) = stub {
        let base = dir.join(j.role).join(&j.key);
        let pick = [base.join(format!("r{}", j.round)), base.clone()].into_iter().find(|p| p.is_dir());
        let Some(src) = pick else {
            return json!({"role": j.role, "key": j.key, "round": j.round, "stub": "none"});
        };
        let n = copy_into(&src, &j.cwd).unwrap_or(0);
        if let Ok(q) = std::fs::read_to_string(src.join("ASK")) {
            let env = Env { project: project.to_path_buf(), root: Some(root.to_path_buf()), json: false };
            let mut sa: SpecAskArgs = parse(&[q.trim()]);
            sa.question = q.trim().into();
            sa.module = module.clone();
            let _ = crate::spec_ask::run(&env, &sa);
        }
        // planner stub: answer every open question with the text in ANSWER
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
        return json!({"role": j.role, "key": j.key, "round": j.round, "stub": src.display().to_string(), "files": n});
    }
    let log_dir = project.join(".tfa/agents");
    let _ = std::fs::create_dir_all(&log_dir);
    let log = log_dir.join(format!("{}_{}_r{}.log", j.role, j.key, j.round));
    let exe_dir = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)).unwrap_or_default();
    let path = std::env::join_paths(std::iter::once(exe_dir).chain(std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()))).unwrap_or_default();
    let mut c = Command::new(crate::util::resolve_prog("claude"));
    c.args(["-p", &j.prompt, "--permission-mode", "bypassPermissions", "--output-format", "json"]);
    if let Some(s) = settings {
        c.arg("--settings").arg(s);
    }
    c.arg("--add-dir").arg(root).arg("--add-dir").arg(project);
    c.current_dir(&j.cwd).env("FTA_ROLE", j.role).env("FTA_REFERENCE_ROOT", refs).env("CLAUDE_PLUGIN_ROOT", root).env("PATH", path);
    if std::env::var_os("FTA_GPU_LOCK").is_none() {
        c.env("FTA_GPU_LOCK", project.join(".tfa/gpu-lock"));
    }
    match &module {
        Some(m) => c.env("FTA_MODULE", m),
        None => c.env_remove("FTA_MODULE"),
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
        Ok(mut ch) => loop {
            if let Ok(Some(s)) = ch.try_wait() {
                break s.code();
            }
            if t0.elapsed().as_secs_f64() > timeout {
                let _ = ch.kill();
                break None;
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
        },
        Err(e) => {
            let _ = std::fs::write(&log, format!("cannot start claude: {e}"));
            None
        }
    };
    // `--output-format json`: keep the agent's final text as the log, its token usage in the record
    let raw = std::fs::read_to_string(&log).unwrap_or_default();
    let mut usage = J::Null;
    if let Some(v) = raw.lines().rev().find_map(|l| serde_json::from_str::<J>(l.trim()).ok().filter(|v| v["type"] == "result")) {
        let _ = std::fs::write(&log, v["result"].as_str().unwrap_or(&raw));
        let u = &v["usage"];
        let n = |k: &str| u[k].as_u64().unwrap_or(0);
        usage = json!({"input": n("input_tokens"), "output": n("output_tokens"), "cache_read": n("cache_read_input_tokens"), "cache_write": n("cache_creation_input_tokens"),
            "total": n("input_tokens") + n("output_tokens") + n("cache_read_input_tokens") + n("cache_creation_input_tokens"), "cost_usd": v["total_cost_usd"], "turns": v["num_turns"]});
    }
    json!({"role": j.role, "key": j.key, "round": j.round, "exit": code, "secs": t0.elapsed().as_secs(), "log": log.display().to_string(), "tokens": usage})
}

pub fn run(env: &Env, a: &GoNativeArgs) -> Res<Outcome> {
    let root = env.plugin_root()?;
    let stub = a.agents.strip_prefix("stub:").map(|d| env.path(d));
    if stub.is_none() && a.agents != "claude" {
        return Ok(Outcome::fail(&format!("--agents {}: expected claude or stub:<dir>", a.agents), "tfa go --flow native --agents claude"));
    }
    let prev: J = load(&env.path(paths::FLOW)).unwrap_or(J::Null);
    let state = json!({
        "flow": "native", "started": crate::util::now(), "agents_mode": a.agents, "entry": a.entry.clone().or_else(|| prev["entry"].as_str().map(String::from)),
        "stage": "start", "measurements": [], "agents": [], "events": [], "questions_routed": prev["questions_routed"].clone().as_array().cloned().unwrap_or_default(),
        // a resumed run must beat the best verified build of the last run, not just its own first round
        "best": if prev["best"]["commit"].is_string() && env.path(&format!(".tfa/final/rounds/r{}/speed.json", prev["best"]["round"].as_u64().unwrap_or(0))).exists() { prev["best"].clone() } else { J::Null },
    });
    if a.max_repairs == 0 {
        // design once: the agents' stop hook must not build and verify behind their back
        std::env::set_var("FTA_NO_STOP_CHECK", "1");
    }
    let mut f = Flow { env, a, root, state, stub };
    f.save()?;
    f.go()
}
