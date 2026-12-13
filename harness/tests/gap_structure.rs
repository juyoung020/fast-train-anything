use serde_json::json;
use tfa::contract_types::Contract;

#[test]
fn structure_rows_flag_many_launches_rereads_and_local_memory() {
    let g = json!({"launches_per_step": 129.0, "global_roundtrip_bytes_per_step": 4096.0,
        "step": {"graph_launches": 1.0, "host_transfer_bytes_per_step": -0.0, "host_sync_pct": 1.0},
        "kernels": [
            {"kernel": "env_step", "launches_per_step": 128.0, "dram_ratio": 2.5, "global_roundtrip_bytes_per_step": 4096.0,
             "structure": {"grid_blocks": 1.0, "block_threads": 512.0, "waves": 0.01, "theoretical_occupancy_pct": 33.0, "achieved_occupancy_pct": 20.0,
                           "smem_static_bytes": 4416.0, "smem_dynamic_bytes": 0.0, "shared_wavefronts": 1440.0, "regs_per_thread": 76.0, "local_bytes_per_thread": 40.0, "local_bytes": 4096.0}},
            {"kernel": "rollout", "launches_per_step": 1.0, "dram_ratio": 1.0,
             "structure": {"grid_blocks": 80.0, "block_threads": 256.0, "waves": 1.1, "local_bytes_per_thread": 40.0, "local_bytes": 0.0}}
        ]});
    let rows = tfa::gap::structure_rows(&g);
    assert_eq!(rows[0][2], "1 x 512");
    assert_eq!(rows[0][4], "33 / 20");
    assert_eq!(rows[0][6], "1440");
    let c = rows[0].last().unwrap();
    assert!(c.contains("P4 many launches") && c.contains("B1/B3 rereads") && c.contains("B5 under one wave") && c.contains("P5 local memory"), "{c}");
    let c = rows[1].last().unwrap();
    assert!(c.contains("P4 ok") && c.contains("B1/B3 ok") && c.contains("B5 ok") && c.contains("P5 ok"), "{c}");
    let step = tfa::gap::structure_step(&g);
    assert!(step.contains("launches per step 129.0") && step.contains("host copies inside the step 0 B"), "{step}");
    assert_eq!(tfa::gap::structure_md(&g).lines().filter(|l| l.starts_with("| ")).count(), 3);
}

#[test]
fn roundtrip_counts_buffers_another_kernel_reads() {
    let c = Contract::load(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cartpole_ppo/contract.yaml")).unwrap();
    let l = tfa::sol::launches(&c).unwrap();
    let rt = tfa::gap::roundtrip_bytes(&c, &l).unwrap();
    assert!(rt.values().any(|b| *b > 0.0), "{rt:?}");
    for k in &c.kernels {
        let shared = k.writes.iter().any(|w| c.kernels.iter().any(|o| o.name != k.name && o.reads.contains(w)));
        assert_eq!(rt[&k.name] > 0.0, shared && l.get(&k.name).copied().unwrap_or(0.0) > 0.0, "{}", k.name);
    }
}
