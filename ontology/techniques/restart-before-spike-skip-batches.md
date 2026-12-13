# On a loss spike roll back to a checkpoint about 100 steps earlier and skip 200-500 batches (assumes bitwise determinism) (`restart-before-spike-skip-batches`)

- Category: `training-loop`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: On a loss spike, return to a checkpoint about 100 steps earlier and skip 200-500 batches (assuming bitwise determinism)

## Cases

### [ref/google](../../analyses/ref__google.md)

- Evidence: [https://arxiv.org/abs/2204.02311 · Section 5 Training Instability](https://arxiv.org/abs/2204.02311)
- Use in training: Response to instability

