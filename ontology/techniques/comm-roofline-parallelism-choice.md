# Choose DP/FSDP/TP/EP extents quantitatively from collective cost formulas (AllGather/ReduceScatter ~ B/W, AllReduce 2x) (`comm-roofline-parallelism-choice`)

- Category: `parallelism-model`
- Bottleneck: `communication`, `network-bandwidth`
- Repositories: 1

Also known as: Quantitatively decide DP·FSDP·TP·EP ranges via collective cost formulas (AllGather/ReduceScatter ≈ B/W, AllReduce 2x)

## Cases

### [jax-ml/scaling-book](../../analyses/jax-ml__scaling-book.md)

- Evidence: [sharding.md · AllGather time depends only on array size and bandwidth, not number of devices](https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/sharding.md), [gpus.md · DP/ZeRO need ~2500 tokens per GPU; TP comm-bound when Y > F/2475](https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/gpus.md), [training.md · X_opt = sqrt(B/F · M_X/M_Y · N) (optimal FSDP size)](https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/training.md)
- Use in training: In multi-GPU RL training, if per-GPU batch is below the threshold use DP + larger batches instead of TP·FSDP, and verify comm-overlap assumptions
- Pitfalls: H100 NVLink nominal 450GB/s but hard to exceed 370GB/s in practice
- Pitfalls: SHARP theoretically 2x, measured ~30% improvement
- Pitfalls: MoE critical batch is E/k times larger

```
Takeaway: Data parallelism and ZeRO sharding require a per-GPU batch size of about 2500 tokens
to be compute-bound on an H100 or B200 ...
Takeaway: Tensor parallelism over an axis of size Y ... becomes communication-bound when Y > F / 2475
```

