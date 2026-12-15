use crate::native_cli::{paths, BaselineArgs, Env};
use crate::result_types::{save, Speed};
use crate::status_types::{CaseStatus, ModuleStatus, Status};
use crate::util::{shell_split, Outcome, Res};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as J};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const PROGRAM: &str = ".tfa/baseline/program.json";
pub const OUTPUT: &str = ".tfa/baseline/output.txt";
pub const MODULE: &str = "program";
pub const BRANCH: &str = "tfa";
pub const PLAIN_RUNS: usize = 3;

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Check {
    Truth,
    Oracle(String),
    Output(String),
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Program {
    pub dir: String,
    pub branch: String,
    pub build: String,
    pub run: String,
    pub timed_args: Vec<String>,
    pub status: String,
    pub check: Check,
}

impl Program {
    pub fn rebuild() -> Program {
        Program {
            dir: paths::NATIVE.into(),
            branch: "main".into(),
            build: "cargo build --release".into(),
            run: String::new(),
            timed_args: vec!["--fta-final".into()],
            status: paths::STATUS.into(),
            check: Check::Truth,
        }
    }

    pub fn load(project: &Path) -> Program {
        crate::result_types::load(&project.join(PROGRAM)).unwrap_or_else(|_| Program::rebuild())
    }

    pub fn in_place(&self) -> bool {
        self.dir == "."
    }

    pub fn modules(&self) -> Option<Vec<String>> {
        self.in_place().then(|| vec![MODULE.into()])
    }
}

pub fn is_recordable(entry: &[String]) -> bool {
    let Some(p) = entry.first() else { return false };
    let stem = Path::new(p).file_stem().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
    stem.starts_with("python") || stem == "py" || p.ends_with(".py") || stem == "uv" || stem == "conda"
}

pub fn build_command(dir: &Path, entry: &str) -> String {
    let first = shell_split(entry).into_iter().next().unwrap_or_default().replace('\\', "/");
    let cargo = match first.split("target/release/").nth(1) {
        Some(bin) => format!("cargo build --release --bin {}", bin.trim_end_matches(".exe")),
        None => "cargo build --release".into(),
    };
    [
        ("Cargo.toml", cargo.as_str()),
        ("CMakeLists.txt", "cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release"),
        ("Makefile", "make"),
    ]
    .iter()
    .find(|(f, _)| dir.join(f).exists())
    .map(|(_, c)| c.to_string())
    .unwrap_or_default()
}

pub fn git(dir: &Path, args: &[&str]) -> Res<String> {
    let o = std::process::Command::new("git").args(args).current_dir(dir).output().map_err(|e| format!("git: {e}"))?;
    if o.status.success() {
        Ok(String::from_utf8_lossy(&o.stdout).to_string())
    } else {
        Err(format!("git {}: {}", args.join(" "), String::from_utf8_lossy(&o.stderr).trim()))
    }
}

fn commit(dir: &Path, msg: &str) -> Res {
    git(dir, &["add", "-A", "--", "."])?;
    if git(dir, &["diff", "--cached", "--quiet"]).is_err() {
        git(dir, &["-c", "user.name=tfa", "-c", "user.email=tfa@local", "commit", "-q", "-m", msg])?;
    }
    Ok(())
}

fn exclude(project: &Path, paths: &[String]) -> Res {
    let top = PathBuf::from(git(project, &["rev-parse", "--show-toplevel"])?.trim());
    let file = top.join(".git").join("info").join("exclude");
    let abs = std::path::absolute(project).unwrap_or(project.to_path_buf());
    let rel = abs.strip_prefix(std::path::absolute(&top).unwrap_or(top.clone())).map(|p| p.display().to_string().replace('\\', "/")).unwrap_or_default();
    let mut text = std::fs::read_to_string(&file).unwrap_or_default();
    for p in paths {
        let line = if rel.is_empty() { format!("/{p}") } else { format!("/{rel}/{p}") };
        if !text.lines().any(|l| l.trim() == line) {
            if !text.is_empty() && !text.ends_with('\n') {
                text.push('\n');
            }
            text += &format!("{line}\n");
        }
    }
    if let Some(d) = file.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    std::fs::write(&file, text).map_err(|e| e.to_string())
}

fn own_branch(project: &Path) -> Res {
    if git(project, &["rev-parse", "--is-inside-work-tree"]).is_err() {
        git(project, &["init", "-q"])?;
    }
    exclude(project, &[".tfa/".into()])?;
    if git(project, &["rev-parse", "--abbrev-ref", "HEAD"]).map(|b| b.trim() != BRANCH).unwrap_or(true) {
        git(project, &["checkout", "-q", "-B", BRANCH])?;
    }
    commit(project, "tfa: reference")
}

fn exclude_build_outputs(project: &Path) -> Res {
    let new: Vec<String> = git(project, &["ls-files", "--others", "--exclude-standard", "--directory"])?.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
    exclude(project, &new)
}

pub struct RunOut {
    pub wall_us: f64,
    pub ok: bool,
    pub stdout: Vec<u8>,
    pub stderr: String,
}

pub fn argv(cmd: &str, dir: &Path) -> Vec<String> {
    let mut w = shell_split(cmd);
    if let Some(p) = w.first_mut() {
        let path = Path::new(p.as_str());
        if path.is_relative() && (p.contains('/') || p.contains('\\') || dir.join(path).is_file()) {
            *p = dir.join(path).display().to_string();
        }
    }
    w
}

pub fn run_once(cmd: &str, dir: &Path) -> Res<RunOut> {
    let w = argv(cmd, dir);
    let Some((prog, args)) = w.split_first() else { return Err("empty command".into()) };
    let mut c = std::process::Command::new(crate::util::resolve_prog(prog));
    c.args(args).current_dir(dir).stdin(std::process::Stdio::null());
    let t0 = Instant::now();
    let o = c.output().map_err(|e| format!("{cmd}: {e}"))?;
    Ok(RunOut { wall_us: t0.elapsed().as_secs_f64() * 1e6, ok: o.status.success(), stdout: o.stdout, stderr: String::from_utf8_lossy(&o.stderr).to_string() })
}

pub fn fastest(cmd: &str, dir: &Path) -> Res<Vec<RunOut>> {
    let mut v = vec![];
    for _ in 0..PLAIN_RUNS {
        let _g = crate::util::gpu_lock();
        v.push(run_once(cmd, dir)?);
    }
    v.sort_by(|a, b| a.wall_us.total_cmp(&b.wall_us));
    Ok(v)
}

pub fn check(p: &Program, project: &Path) -> Res<Option<String>> {
    let dir = project.join(&p.dir);
    match &p.check {
        Check::Truth => Err("the truth check is tfa verify".into()),
        Check::Oracle(cmd) => {
            let o = crate::baseline::sh(cmd, &dir, &[]).map_err(|e| format!("oracle `{cmd}`: {e}"))?;
            Ok((!o.status.success()).then(|| format!("`{cmd}` exits {:?}:\n{}\n{}", o.status.code(),
                tail(&String::from_utf8_lossy(&o.stdout), 12), tail(&String::from_utf8_lossy(&o.stderr), 12))))
        }
        Check::Output(want) => {
            let want = std::fs::read(project.join(want)).map_err(|e| format!("{want}: {e}"))?;
            let r = run_once(&p.run, &dir)?;
            if !r.ok {
                return Ok(Some(format!("`{}` failed:\n{}", p.run, tail(&r.stderr, 12))));
            }
            Ok(first_diff(&want, &r.stdout).map(|(line, w, g)| format!("output of `{}` differs from the reference's at line {line}:\n  want: {w}\n  got:  {g}", p.run)))
        }
    }
}

pub fn status_of(failure: Option<&str>) -> Status {
    let case = CaseStatus { name: "reference output".into(), layer: "oracle".into(), pass: failure.is_none(), last_fail: failure.map(String::from) };
    Status { modules: [(MODULE.to_string(), ModuleStatus { cases: vec![case] })].into(), written_by: crate::status_types::WRITER.into(), at: crate::util::now() }
}

fn tail(s: &str, n: usize) -> String {
    let l: Vec<&str> = s.lines().collect();
    l[l.len().saturating_sub(n)..].join("\n")
}

pub fn first_diff(want: &[u8], got: &[u8]) -> Option<(usize, String, String)> {
    if want == got {
        return None;
    }
    let (w, g) = (String::from_utf8_lossy(want), String::from_utf8_lossy(got));
    let (wl, gl): (Vec<&str>, Vec<&str>) = (w.lines().collect(), g.lines().collect());
    let i = (0..wl.len().max(gl.len())).find(|&i| wl.get(i) != gl.get(i)).unwrap_or(0);
    Some((i + 1, wl.get(i).unwrap_or(&"<end>").to_string(), gl.get(i).unwrap_or(&"<end>").to_string()))
}

fn fail(what: &str, hint: &str, data: J) -> Outcome {
    let text = format!("FAIL baseline {what}\nhint: {hint}");
    Outcome::new("fail", json!({"error": what, "hint": hint, "detail": data}), text)
}

pub fn baseline(env: &Env, a: &BaselineArgs) -> Res<Outcome> {
    let project = std::path::absolute(&env.project).map_err(|e| e.to_string())?;
    let out = std::path::absolute(env.path(&a.out)).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let _ = crate::bootstrap::bootstrap(&project);
    if let Err(e) = own_branch(&project) {
        return Ok(fail(&format!("git: {e}"), "the reference is kept on git branch `tfa`; resolve the git error above", J::Null));
    }
    let build = build_command(&project, &a.entry);
    if !build.is_empty() {
        let o = crate::baseline::sh(&build, &project, &[]).map_err(|e| format!("{build}: {e}"))?;
        if !o.status.success() {
            return Ok(fail(&format!("`{build}` fails on the reference"), "the reference must build as it is",
                json!(tail(&format!("{}\n{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)), 20))));
        }
        exclude_build_outputs(&project)?;
    }
    let run = a.entry.clone();
    let runs = fastest(&run, &project)?;
    if let Some(r) = runs.iter().find(|r| !r.ok) {
        return Ok(fail(&format!("`{run}` fails on the reference"), "the entry must run as it is from the project directory", json!(tail(&r.stderr, 20))));
    }
    let check = match &a.external_oracle {
        Some(cmd) => {
            let o = crate::baseline::sh(cmd, &project, &[]).map_err(|e| format!("oracle `{cmd}`: {e}"))?;
            if !o.status.success() {
                return Ok(fail("external oracle fails on the reference itself", "the check must pass on the unmodified program before it can judge a changed one",
                    json!(tail(&String::from_utf8_lossy(&o.stdout), 12))));
            }
            Check::Oracle(cmd.clone())
        }
        None => {
            if let Some((line, w, g)) = runs.windows(2).find_map(|p| first_diff(&p[0].stdout, &p[1].stdout)) {
                return Ok(fail(&format!("the reference's output differs between two runs at line {line} ({w:?} vs {g:?})"),
                    "the output is not a fixed answer (it prints times or random values); pass --external-oracle \"<command that exits 0 when the result is the same>\"", J::Null));
            }
            std::fs::write(project.join(OUTPUT), &runs[0].stdout).map_err(|e| e.to_string())?;
            Check::Output(OUTPUT.into())
        }
    };
    let prog = Program { dir: ".".into(), branch: BRANCH.into(), build, run: run.clone(), timed_args: vec![], status: ".tfa/status.json".into(), check };
    save(&project.join(PROGRAM), &prog)?;
    status_of(None).save(&project.join(&prog.status))?;
    let _ = profile(env, &out.join("prof"), &argv(&run, &project), &project);
    let step_us = runs[0].wall_us;
    let eps = a.env_per_step.unwrap_or(1);
    let speed = Speed {
        steps_per_s: 1e6 / step_us, env_steps_per_s: 1e6 / step_us * eps as f64, step_median_us: step_us, env_per_step: eps,
        measure_steps: PLAIN_RUNS as u64, confidence: "high".into(), stop: format!("fastest of {PLAIN_RUNS} plain runs"), hold_s: 0.0,
        prof_dir: paths::BASELINE_PROF.into(), gpu_other_processes: vec![],
    };
    save(&project.join(paths::SPEED), &speed)?;
    let text = format!("baseline (program kept in place on git branch `{BRANCH}`): {:.1} us per run of `{run}` (fastest of {PLAIN_RUNS})\nbuild: {}\ncheck: {}\nprofile: {}",
        step_us, if prog.build.is_empty() { "-" } else { &prog.build }, match &prog.check { Check::Oracle(c) => format!("`{c}` exits 0"), _ => format!("output equals {OUTPUT}") }, paths::BASELINE_PROF);
    Ok(Outcome::new("pass", json!({"program": prog, "speed": speed}), text))
}

pub fn profile(env: &Env, dir: &Path, cmd: &[String], cwd: &Path) -> Res {
    let fp = crate::baseline::fta_prof_path(env, None)?;
    let _ = std::fs::remove_dir_all(dir);
    let _g = crate::util::gpu_lock();
    crate::baseline::command(&fp, &crate::baseline::python(None)).args(["--json", "run", "--out"]).arg(dir).args(["--budget", "60", "--"]).args(cmd)
        .current_dir(cwd).stdin(std::process::Stdio::null()).output().map_err(|e| format!("{}: {e}", fp.display()))?;
    Ok(())
}

pub fn hot_lines(prof: &Path, n: usize) -> String {
    let r = std::fs::read_to_string(prof.join("report.md")).unwrap_or_default();
    r.lines().take(n).collect::<Vec<_>>().join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_entries_are_recorded_and_native_entries_kept() {
        assert!(is_recordable(&["python".into(), "train.py".into()]));
        assert!(is_recordable(&["train.py".into()]));
        assert!(!is_recordable(&["target/release/pam-arm".into(), "plan".into()]));
        assert!(!is_recordable(&["./run_sim".into()]));
    }

    #[test]
    fn relative_program_paths_resolve_against_the_program_dir() {
        let d = Path::new("/p");
        assert_eq!(argv("target/release/app plan pick", d)[0], d.join("target/release/app").display().to_string());
        assert_eq!(argv("cargo run", d)[0], "cargo");
    }

    #[test]
    fn cargo_builds_the_binary_the_entry_runs() {
        let d = std::env::temp_dir().join(format!("tfa_build_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("Cargo.toml"), "[workspace]\n").unwrap();
        assert_eq!(build_command(&d, "target/release/pam-arm plan pick m 3"), "cargo build --release --bin pam-arm");
        assert_eq!(build_command(&d, "cargo run --release"), "cargo build --release");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn first_diff_names_the_line() {
        assert_eq!(first_diff(b"a\nb\n", b"a\nb\n"), None);
        assert_eq!(first_diff(b"a\nb\n", b"a\nc\n"), Some((2, "b".into(), "c".into())));
        assert_eq!(first_diff(b"a\n", b"a\nx\n"), Some((2, "<end>".into(), "x".into())));
    }

    #[test]
    fn program_without_file_is_the_rebuild() {
        let d = std::env::temp_dir().join(format!("tfa_prog_{}", std::process::id()));
        let p = Program::load(&d);
        assert_eq!(p, Program::rebuild());
        assert_eq!(p.modules(), None);
        assert!(!p.in_place());
    }
}
