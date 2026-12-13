# Communication-bound criterion: bf16 matmul is compute-bound only when token batch > 240 (`per-chip-batch-comm-roofline`)

- Category: `diagnose`
- Bottleneck: `communication`, `measurement-error`
- Repositories: 1

Also known as: Communication-limit criteria: a bf16 matmul is compute-bound only if token batch > 240, FSDP/DP is communication-bound if per-device batch < 2550/M_X, TP if Y > M_Y·F/2550, optimal FSDP X=sqrt(B/F·M_X/M_Y·N)

## Cases

### [ref/google](../../analyses/ref__google.md)

- Evidence: [https://jax-ml.github.io/scaling-book/roofline/ · Takeaway](https://jax-ml.github.io/scaling-book/roofline/), [https://jax-ml.github.io/scaling-book/training/ · Takeaways](https://jax-ml.github.io/scaling-book/training/)
- Use in training: Decide parallelism strategy and batch size by calculation first

