# Evenly split sequence workload (24576·L + L²) across DP ranks and microbatches with Karmarkar-Karp differencing (`karmarkar-karp-seqlen-balance`)

- Category: `scheduling-batching`
- Bottleneck: `load-imbalance`, `straggler`
- Repositories: 2

Also known as: Choice of micro-batch packing algorithm - FFD (default) or Karmarkar-Karp / Divide sequence workload (24576·L + L^2) evenly across DP ranks and micro-batches with the Karmarkar-Karp differencing method

## Cases

### [areal-project/AReaL](../../analyses/areal-project__AReaL.md)

- Evidence: [docs/en/algorithms/sequence_packing.md · MicroBatchSpec.packing_algorithm](https://github.com/areal-project/AReaL/blob/792554ffe7a50fbcde5c66ab843eeb46737fffd2/docs/en/algorithms/sequence_packing.md)
- Use in training: Balance token counts across DP ranks to reduce sync waiting
- Pitfalls: KK is O(n log n * k), costlier than FFD but better balanced

```
mb_spec:
  max_tokens_per_mb: 8192
  packing_algorithm: kk    # Options: "ffd" (default), "kk"
```

### [verl-project/verl](../../analyses/verl-project__verl.md)

- Evidence: [verl/utils/tensor/seqlen_balancing.py · karmarkar_karp](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/utils/tensor/seqlen_balancing.py), [verl/utils/tensor/seqlen_balancing.py · calculate_workload](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/utils/tensor/seqlen_balancing.py)
- Use in training: Reduce the slowest rank (synchronization wait) when rollout lengths are ragged
- Pitfalls: Matching only length sums makes times differ across ranks because of the L^2 attention cost of long sequences
- Pitfalls: The coefficients are calibration values for 7B (hidden 4096)

```
FLOPs ≈ 12 * hidden_size² * seqlen + 2 * hidden_size * seqlen²
The constants are calibrated for a 7B model (hidden_size=4096), yielding:
workload ∝ 24576 * seqlen + seqlen²
return 24576 * seqlen_list + seqlen_list**2
```

