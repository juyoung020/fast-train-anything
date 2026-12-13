# Weight later time windows by exp(-ε ΣL_j) of cumulative earlier residuals (causal training) (`causal-time-weighting`)

- Category: `training-loop`
- Bottleneck: `iteration-count`, `sample-efficiency`
- Repositories: 1

Also known as: Weight later segments by exp(-ε ΣL_j) from the cumulative residual of earlier time segments (causal training)

## Cases

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- Evidence: [pinneapple_neural/trainer/causal.py · CausalWeightScheduler](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/causal.py)
- Use in training: In long-horizon prediction (world model, rollout loss), weight so earlier time steps are fit first.

