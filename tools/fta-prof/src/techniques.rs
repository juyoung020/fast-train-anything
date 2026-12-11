//! Finding rule id -> ontology technique ids (ontology/cards/card_map.yaml).
//! Every id here is checked against card_map.yaml by a unit test.
//! `RULES` is the one authoritative list of finding ids (analyzer rules and collector findings alike);
//! `RULE_IDS` (also `analyze::RULE_IDS`) is derived from it. Add a new rule id here, nowhere else.

pub const RULES: &[(&str, &[&str])] = &[
    ("gpu-idle", &["cuda-graph-capture", "async-dispatch-no-sync", "gpu-resident-rollout", "copy-compute-stream-overlap", "cpu-gpu-correlation-linking"]),
    ("host-sync-in-loop", &["async-dispatch-no-sync", "async-metrics-bookkeeping", "cuda-graph-capture", "gpu-resident-rollout"]),
    ("small-kernel-launch-bound", &["cuda-graph-capture", "kernel-fusion", "elementwise-chain-fusion", "launch-coalescing", "multi-reduction-single-launch", "persistent-megakernel-taskgraph", "programmatic-dependent-launch"]),
    ("memcpy-pageable", &["pinned-host-staging", "pinned-ring-async-h2d"]),
    ("h2d-in-step", &["gpu-resident-rollout", "gpu-resident-dataset-augmentation", "pinned-ring-async-h2d", "copy-compute-stream-overlap"]),
    ("low-occupancy", &["occupancy-sized-persistent-grid", "regcap-from-target-occupancy", "register-cap-sweep"]),
    ("register-spill", &["register-spill-avoid-reload", "register-cap-sweep", "regcap-from-target-occupancy"]),
    ("bank-conflict", &["smem-swizzle-bank-conflict", "replicated-smem-table-bank-conflict"]),
    ("uncoalesced", &["coalesced-thread-mapping", "warp-coalesced-requests", "vectorized-128bit-loads"]),
    ("dram-bound", &["kernel-fusion", "fusion-by-saved-bytes", "bf16-obs-storage", "vectorized-128bit-loads", "roofline-analysis"]),
    ("compute-bound", &["tensor-core-mma-fragments", "register-blocked-microkernel", "hierarchical-tiling-block-warp-thread", "roofline-analysis"]),
    ("latency-bound", &["occupancy-sized-persistent-grid", "register-blocked-microkernel", "programmatic-dependent-launch", "roofline-analysis"]),
    ("tail-effect", &["wave-quantization-tile-select", "split-k-stream-k", "occupancy-sized-persistent-grid"]),
    ("throttle", &["gpu-clock-boost", "achievable-peak-measurement"]),
    ("cpu-oversubscription", &["thread-affinity-pinning", "cgroup-aware-worker-count", "memory-aware-worker-count", "numa-cpu-binding"]),
    ("lock-contention", &["lock-free-shm-broadcast-ring", "low-overhead-thread-pool", "dedicated-stage-thread-pool"]),
    ("python-overhead", &["torch-compile-fullgraph", "jit-whole-step", "compiled-hotspot-with-python-fallback", "env-native-vectorization", "cuda-graph-capture"]),
    ("page-faults", &["numa-first-touch", "pinned-host-staging", "persistent-output-buffers"]),
    ("straggler-rank", &["global-batch-load-balance-loss", "cp-causal-load-balance-pad"]),
    ("data-loader-stall", &["async-prefetch-overlap", "bounded-prefetch-pump", "gpu-resident-dataset-augmentation", "full-batch-no-dataloader", "compute-io-overlap-async"]),
    ("comm-exposed", &["communication-overlap-streams", "bucketed-grad-reduce-overlap", "comm-compute-reorder"]),
    ("cuda-graph-candidate", &["cuda-graph-capture", "cuda-graph-scope-selection", "graph-capturable-optimizer"]),
    ("graph-reinstantiate", &["cuda-graph-node-param-patch", "conditional-graph-nodes", "graph-address-census"]),
    ("gpu-oom", &["expandable-segments-allocator", "activation-checkpoint-primitive", "allocator-aware-chunking"]),
    ("alloc-in-step", &["arena-allocator-no-malloc-hotpath", "binned-memory-pool", "persistent-output-buffers"]),
];

/// Every finding rule id, in `RULES` order.
pub const RULE_IDS: [&str; RULES.len()] = {
    let mut o = [""; RULES.len()];
    let mut i = 0;
    while i < RULES.len() { o[i] = RULES[i].0; i += 1; }
    o
};

pub fn for_rule(id: &str) -> Vec<String> {
    RULES.iter().find(|(r, _)| *r == id).map(|(_, t)| t.iter().map(|s| s.to_string()).collect()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_technique_ids_exist_in_card_map() {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ontology/cards/card_map.yaml");
        let text = std::fs::read_to_string(&p).expect("card_map.yaml");
        let ids: std::collections::HashSet<&str> = text.lines().filter(|l| !l.starts_with(' ') && !l.starts_with('#') && l.ends_with(':')).map(|l| l.trim_end_matches(':')).collect();
        assert!(ids.len() > 1000);
        for (rule, ts) in RULES {
            assert!(!ts.is_empty(), "{rule} has no techniques");
            for t in *ts {
                assert!(ids.contains(t), "rule {rule}: technique `{t}` not in card_map.yaml");
            }
        }
    }
    #[test]
    fn every_rule_mapped() {
        for r in RULE_IDS {
            assert!(!for_rule(r).is_empty(), "{r}");
        }
    }
}
