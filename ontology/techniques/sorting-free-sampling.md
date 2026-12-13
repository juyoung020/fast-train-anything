# Sort-free top-K/top-P sampling: inverse-CDF sample from uniform RNG, then reject/retry with two-pivot bisection (block scan and reduction) (`sorting-free-sampling`)

- Category: `postprocessing-reduction`
- Bottleneck: `algorithmic-complexity`, `host-sync`, `postprocessing-cost`
- Repositories: 1

Also known as: Sort-free Top-K/Top-P sampling — sample via inverse CDF of a uniform random number, then reject/retry with two-pivot bisection (block scan/reduction)

## Cases

### [flashinfer-ai/flashinfer](../../analyses/flashinfer-ai__flashinfer.md)

- Evidence: [include/flashinfer/sampling.cuh · TopPSamplingFromProbKernel (low, high, pivot_0, pivot_1)](https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/include/flashinfer/sampling.cuh)
- Use in training: Sample large discrete action spaces for RL policies on the GPU without sorting or host round trips
- Pitfalls: Pivot computation uses IEEE math without FTZ (#769/#774) — prevents nondeterminism and infinite loops
- Pitfalls: probs *= inv_temp can push probabilities above 1 at low temperature (PR #5088 comment)
- Pitfalls: Deterministic scan is slower than cub::BlockScan (comment)

```
float low = 0, high = 1.f;
float pivot_0 = probs[row_idx * d + sampled_id];
float pivot_1 = ieee_mul(ieee_add(pivot_0, high), 0.5f);
probs_gt_pivot_0[j] = {(probs_vec[j] > pivot_0) ? probs_vec[j] : 0, ...};
```

