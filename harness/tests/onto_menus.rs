//! Slot menus built from the shipped ontology stay short and respect owner vetoes.
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}

#[test]
fn slot_menus_are_capped_and_vetoed() {
    let (m, notes) = tfa::native_new::menus(&root()).unwrap();
    assert!(notes.is_empty(), "{notes:?}");
    for (kind, menu) in &m.menu {
        assert!(menu.len() <= tfa::native_new::MENU_CAP + 1, "{kind}: {}", menu.len());
        for (id, d) in menu {
            assert!(!d.trim().is_empty(), "{kind}: {id} has no description");
        }
        eprintln!("{kind}: {}", menu.len());
    }
    // sim rejects differentiable-simulation techniques; algo must not bring them back on slot:integrator
    let integ = &m.menu["integrator"];
    assert!(!integ.iter().any(|(i, _)| i == "implicit-function-ad"), "owner veto leaked");
}

#[test]
fn coverage_placement_passes() {
    let r = root();
    let vocab = tfa::placement_types::Vocab::load(&r.join("ontology/cards/vocab.yaml")).unwrap();
    let rep = tfa::card_coverage::check(&r, &vocab, &r.join("ontology/cards/placement"), &r.join("native/fta-core/parts")).unwrap();
    assert!(rep.ok(), "not embedded {:?} conflicts {:?}", rep.not_embedded.iter().take(3).collect::<Vec<_>>(), rep.conflicts.iter().take(3).collect::<Vec<_>>());
}
