# Track residency of GPU tensor handles to avoid unnecessary gathers (device-to-host copies) (`gpu-residency-tracking`)

- Category: `gpu-residency`
- Bottleneck: `gpu-idle`, `host-sync`, `pcie-transfer`
- Repositories: 1

Also known as: Track whether GPU tensor handles are resident to avoid unnecessary gathers (device-to-host copies)

## Cases

### [runmat-org/runmat](../../analyses/runmat-org__runmat.md)

- Evidence: [crates/runmat-accelerate/src/fusion_residency.rs · mark, is_resident, clear_inputs](https://github.com/runmat-org/runmat/blob/6bd84db710142e9ed7d4a486fd7635925bc5d67f/crates/runmat-accelerate/src/fusion_residency.rs)
- Use in training: Track whether rollout buffers and observations are on the GPU and allow host round trips only explicitly
- Pitfalls: A global Mutex<HashSet> lock sits in the hot path

