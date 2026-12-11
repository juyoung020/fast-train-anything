//! T0: fta-prof reads the harness fixture contract (shared field names).
#[test]
fn fta_prof_reads_fixture_contract() {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../harness/tests/fixtures/cartpole_ppo/contract.yaml");
    let c = fta_prof::contract::Contract::load(&p).unwrap();
    assert!(c.kernels.len() >= 10);
    for k in &c.kernels {
        let (bytes, _) = c.expected(k).unwrap_or_else(|e| panic!("{}: {e}", k.name));
        assert!(bytes > 0.0, "{}", k.name);
    }
}
