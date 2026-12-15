use serde_json::json;

#[test]
fn prompt_carries_the_latest_measurements() {
    let d = std::env::temp_dir().join(format!("tfa_measured_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join(".tfa/native")).unwrap();
    std::fs::create_dir_all(d.join(".tfa/baseline")).unwrap();
    assert_eq!(tfa::agent_native::measured_context(&d), "");
    std::fs::write(d.join(".tfa/native/resources.json"), json!({"rollout": {"regs": 96, "stack_bytes": 40, "spill_store_bytes": 0, "spill_load_bytes": 0, "smem_bytes": 33872, "cmem_bytes": 0}, "fta_region_cal_kernel": {"regs": 10, "stack_bytes": 0, "spill_store_bytes": 0, "spill_load_bytes": 0, "smem_bytes": 0, "cmem_bytes": 0}}).to_string()).unwrap();
    std::fs::write(d.join(".tfa/baseline/speed.json"), json!({"step_median_us": 40814.7}).to_string()).unwrap();
    std::fs::write(d.join(".tfa/gap.json"), json!({"step_us": 431.3, "ideal_us": 49.5, "global_roundtrip_bytes_per_step": 85900.0, "kernels": [
        {"kernel": "rollout", "measured_us_per_step": 150.2, "bound_us": 1.2, "dram_ratio": 0.3, "phases": [{"phase": "physics", "us_per_step": 12.5}],
         "structure": {"grid_blocks": 1.0, "block_threads": 544.0, "waves": 0.014, "achieved_occupancy_pct": 2.1, "local_bytes": 0.0, "shared_bank_conflicts": 120.0}}]}).to_string()).unwrap();
    let s = tfa::agent_native::measured_context(&d) + &tfa::agent_native::kernel_context(&d);
    assert!(s.contains("## Measured") && s.contains("never recompute"), "{s}");
    assert!(s.contains("step 431.3 us") && s.contains("95x the reference"), "{s}");
    assert!(s.contains("- rollout: 96 regs, static smem 33872 B, spill 0/0 B, stack 40 B"), "{s}");
    assert!(s.contains("150 us/step") && s.contains("grid 1x544") && s.contains("phase physics 12.50 us/step"), "{s}");
    assert!(!s.contains("fta_region_cal_kernel"), "{s}");
    let _ = std::fs::remove_dir_all(&d);
}
