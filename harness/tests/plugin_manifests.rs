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
    for step in ["doctor", "profile", "pillar", "plan", "record", "diff", "gate", "bench", "report"] {
        assert!(skill.contains(step), "SKILL.md flow misses {step}");
    }
}
