# Split the L-BFGS budget into rounds, resampling the batch and resetting history each round (`multi-round-lbfgs-resample`)

- Category: `gradient-based`
- Bottleneck: `iteration-count`, `memory-capacity`
- Repositories: 1

Also known as: Split the L-BFGS budget into several rounds, resampling the batch and resetting history each round

## Cases

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- Evidence: [pinneapple_neural/trainer/lbfgs_finetune.py · multi_round_lbfgs](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/lbfgs_finetune.py)
- Use in training: Use a fresh batch each round in the second-order finishing stage and limit curvature-buffer memory to one round.
- Pitfalls: Fixed-batch L-BFGS overfits to the noise of that sample

```
a single 600-iteration/large-batch L-BFGS phase thrashed memory for days with zero
usable progress, traced to history_size=50's curvature-pair buffer never resetting
```

