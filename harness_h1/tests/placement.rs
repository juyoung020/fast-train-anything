//! E2: `tfa card coverage --placement`.
use std::path::{Path, PathBuf};
use tfa::card_coverage::{check, fta_prof_mapping, fta_prof_rules};
use tfa::placement_types::Vocab;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// A tiny plugin root: every card has the given ids; placements written per module.
fn fixture(name: &str, cards: &[(&str, &[&str])], placements: &[(&str, &str)], parts: &[(&str, &str)]) -> PathBuf {
    let d = std::env::temp_dir().join(format!("tfa-placement-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("ontology/cards/placement")).unwrap();
    std::fs::create_dir_all(d.join("parts")).unwrap();
    for m in tfa::native_cli::MODULES {
        let ids = cards.iter().find(|(c, _)| c == m).map(|(_, i)| *i).unwrap_or(&[]);
        let md: String = ids.iter().map(|i| format!("- [ ] {i} — x\n")).collect();
        std::fs::write(d.join(format!("ontology/cards/{m}.md")), md).unwrap();
        let pl = placements.iter().find(|(c, _)| c == m).map(|(_, y)| *y).unwrap_or("[]");
        std::fs::write(d.join(format!("ontology/cards/placement/{m}.yaml")), pl).unwrap();
    }
    for (p, y) in parts {
        std::fs::write(d.join(format!("parts/{p}.yaml")), y).unwrap();
    }
    d
}

fn vocab() -> Vocab {
    Vocab::load(&repo().join("ontology/cards/vocab.yaml")).unwrap()
}

fn run(d: &Path) -> tfa::card_coverage::Report {
    check(d, &vocab(), &d.join("ontology/cards/placement"), &d.join("parts")).unwrap()
}

#[test]
fn every_v1_id_placed() {
    // the real cards: all seven placed, no vocabulary or cross-card problem
    let r = repo();
    let rep = check(&r, &vocab(), &r.join("ontology/cards/placement"), &r.join("native/fta-core/parts")).unwrap();
    assert_eq!(rep.placed.len(), 7, "{rep:?}");
    assert!(rep.ok(), "unplaced {:?}\nextra {:?}\nbad {:?}\nconflicts {:?}", &rep.unplaced[..rep.unplaced.len().min(5)], rep.extra, rep.bad_word, rep.conflicts);
    // and a missing id is caught
    let d = fixture("missing", &[("sim", &["a", "b"])], &[("sim", "- {id: a, place: none, note: x}\n")], &[]);
    let rep = run(&d);
    assert_eq!(rep.unplaced, vec!["sim: b".to_string()]);
    assert!(!rep.ok());
}

#[test]
fn part_placement_matches_embeds() {
    let d = fixture(
        "embeds",
        &[("policy", &["fused-x", "loose-y"])],
        &[("policy", "- {id: fused-x, place: 'part:fused_mlp'}\n- {id: loose-y, place: 'part:fused_mlp'}\n")],
        &[("fused_mlp", "name: fused_mlp\nembeds: [fused-x]\n")],
    );
    let rep = run(&d);
    assert_eq!(rep.not_embedded.len(), 1, "{rep:?}");
    assert!(rep.not_embedded[0].contains("loose-y"));
    // an unknown part is a vocabulary error
    let d = fixture("badpart", &[("policy", &["z"])], &[("policy", "- {id: z, place: 'part:nope'}\n")], &[]);
    assert_eq!(run(&d).bad_word.len(), 1);
}

#[test]
fn unknown_slot_rejected() {
    let d = fixture(
        "slot",
        &[("sim", &["a", "b", "c", "d"])],
        &[("sim", "- {id: a, place: 'slot:warp_magic'}\n- {id: b, place: 'repair:not-a-rule'}\n- {id: c, place: 'harness:fta_prof'}\n- {id: d, place: 'slot:integrator'}\n")],
        &[],
    );
    let rep = run(&d);
    assert_eq!(rep.bad_word.len(), 2, "{:?}", rep.bad_word);
    assert!(rep.bad_word[0].contains("warp_magic") && rep.bad_word[1].contains("not-a-rule"));
}

#[test]
fn cross_card_conflicts_found() {
    let d = fixture(
        "cross",
        &[("sim", &["t", "m", "ok"]), ("verify", &["t", "m", "ok"])],
        &[
            ("sim", "- {id: t, place: v2}\n- {id: m, place: none}\n- {id: ok, place: 'slot:integrator'}\n"),
            ("verify", "- {id: t, place: 'part:philox'}\n- {id: m, place: 'harness:fta_prof'}\n- {id: ok, place: none}\n"),
        ],
        &[],
    );
    let rep = run(&d);
    assert_eq!(rep.conflicts.len(), 2, "{:?}", rep.conflicts);
    assert_eq!(rep.module_local_differences, 1);
}

#[test]
fn fta_prof_rules_parsed() {
    let r = fta_prof_rules();
    assert!(r.contains("host-sync-in-loop") && r.contains("page-faults") && r.len() > 20);
    assert!(fta_prof_mapping()["bank-conflict"].contains(&"smem-swizzle-bank-conflict".to_string()));
}
