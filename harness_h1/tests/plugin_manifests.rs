use std::path::Path;

fn version_of(p: &Path) -> String {
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
    v["version"].as_str().or_else(|| v["plugins"][0]["version"].as_str()).unwrap_or_else(|| panic!("no version in {}", p.display())).to_string()
}

#[test]
fn manifests_match_cargo_version() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let want = env!("CARGO_PKG_VERSION");
    for f in [".claude-plugin/plugin.json", ".claude-plugin/marketplace.json", ".codex-plugin/plugin.json", ".agents/plugins/marketplace.json"] {
        assert_eq!(version_of(&root.join(f)), want, "{f}");
    }
    let mcp: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join(".mcp.json")).unwrap()).unwrap();
    assert_eq!(mcp["mcpServers"]["tfa"]["args"][0], "mcp");
    assert!(root.join("commands/tfa.md").exists());
    let skill = std::fs::read_to_string(root.join("skills/training-fast-anything/SKILL.md")).unwrap();
    assert!(skill.starts_with("---\nname: training-fast-anything"));
    for step in ["doctor", "baseline", "sol", "contract check", "native new", "verify", "card audit", "bisect", "train-eq", "report --native"] {
        assert!(skill.contains(step), "SKILL.md flow misses {step}");
    }
}

fn skill_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("skills/training-fast-anything")
}
fn read(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// Section heading `## Done` (or `**Done**`) present.
fn has_done(s: &str) -> bool {
    s.lines().any(|l| l.trim_start_matches('#').trim().starts_with("Done") && l.starts_with('#')) || s.contains("**Done**")
}

#[test]
fn skill_is_map_with_done_definition_and_example() {
    let s = read(&skill_dir().join("SKILL.md"));
    assert!(s.lines().count() <= 120, "SKILL.md has {} lines (map: <= 120)", s.lines().count());
    assert!(s.contains("examples/cartpole-native"), "SKILL.md must point at the worked example");
    assert!(has_done(&s), "SKILL.md needs a Done section");
    for f in ["spec.md", "verify.md", "contract.md", "interfaces.md", "workflow.md", "agents/planner.md", "agents/worker.md", "agents/judge.md", "agents/repair.md"] {
        assert!(s.contains(f.rsplit('/').next().unwrap()), "SKILL.md does not point at {f}");
        assert!(skill_dir().join(f).exists(), "{f} missing");
    }
}

#[test]
fn briefs_have_goal_context_done() {
    for role in ["planner", "worker", "judge", "repair"] {
        let s = read(&skill_dir().join(format!("agents/{role}.md")));
        for h in ["## Goal", "## Context", "## Done"] {
            assert!(s.contains(h), "agents/{role}.md misses {h}");
        }
        assert!(s.contains("lower bound"), "agents/{role}.md: the speed direction is the lower bounds from tfa sol");
        assert!(s.lines().count() <= 40, "agents/{role}.md is a brief, not a manual");
    }
}

/// Every `tfa <cmd> [<sub>]` written in the skill, its briefs and the slash command is a real command.
#[test]
fn skill_references_only_existing_tools() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut files = vec![root.join("commands/tfa.md")];
    for f in ["SKILL.md", "workflow.md", "verify.md", "spec.md", "domains/rl-env.md", "domains/sim.md", "agents/planner.md", "agents/worker.md", "agents/judge.md", "agents/repair.md"] {
        files.push(skill_dir().join(f));
    }
    let word = |w: &str| !w.is_empty() && !w.starts_with('-') && w.chars().all(|c| c.is_ascii_lowercase() || c == '-');
    let mut seen = std::collections::BTreeSet::new();
    for f in &files {
        let s = read(f);
        for seg in s.split('`').skip(1).step_by(2) {
            let toks: Vec<&str> = seg.split_whitespace().collect();
            for i in 0..toks.len() {
                if toks[i] != "tfa" || i + 1 >= toks.len() || !word(toks[i + 1]) {
                    continue;
                }
                let mut cmd = vec![toks[i + 1].to_string()];
                if let Some(b) = toks.get(i + 2).filter(|b| word(b)) {
                    cmd.push(b.to_string());
                }
                seen.insert((cmd, f.display().to_string()));
            }
        }
    }
    assert!(seen.len() > 10, "found too few tfa commands: {seen:?}");
    for (cmd, f) in &seen {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_tfa")).args(cmd).arg("--help").output().unwrap();
        assert!(out.status.success(), "{f}: `tfa {}` is not a command", cmd.join(" "));
        if cmd.len() == 2 {
            // the second word must be a listed subcommand, unless the command takes a free positional argument
            let parent = std::process::Command::new(env!("CARGO_BIN_EXE_tfa")).arg(&cmd[0]).arg("--help").output().unwrap();
            let ph = String::from_utf8_lossy(&parent.stdout);
            let listed = ph.lines().any(|l| l.trim_start().split_whitespace().next() == Some(cmd[1].as_str()));
            let free = ph.contains("Arguments:");
            assert!(listed || free, "{f}: `tfa {}` unknown subcommand", cmd.join(" "));
        }
    }
}
