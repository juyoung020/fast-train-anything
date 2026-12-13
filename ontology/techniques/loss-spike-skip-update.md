# If loss or grad norm exceeds the 128-step mean + 6σ, multiply by a step_factor=0 tensor to skip the update without host sync (`loss-spike-skip-update`)

- Category: `thread-sync-reduction`
- Bottleneck: `host-sync`, `numerical-drift`
- Repositories: 2

Also known as: If loss or grad norm exceeds the recent 128-step mean + 6 sigma, multiply by a step_factor=0 tensor to skip the update without host sync / Skip the step's update when the loss or gradient norm is a z-score outlier

## Cases

### [allenai/OLMo-core](../../analyses/allenai__OLMo-core.md)

- Evidence: [src/olmo_core/optim/skip_step_optimizer.py · SkipStepOptimizer.get_step_factor (rolling_interval_length=128, sigma_factor=6)](https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/optim/skip_step_optimizer.py)
- Use in training: Conditional updates as device tensor masks; same trick for RL early-stop and clipping decisions.
- Pitfalls: Must use a multiplicative mask instead of an if branch to avoid a sync (docstring tip).

```
loss_std, loss_mean = torch.std_mean(torch.stack(self._losses[:-1]))
step_factor = torch.logical_and(
    (self.latest_loss - loss_mean) <= self.sigma_factor * loss_std,
    (self.latest_grad_norm - grad_norm_mean) <= self.sigma_factor * grad_norm_std,)
```

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- Evidence: [train_gpt2.cu · skip_update_lossz / skip_update_gradz](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.cu), [llmc/outlier_detector.h · OutlierDetector](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/outlier_detector.h)
- Use in training: Cheap safeguard so rare exploding batches do not wreck parameters in long pretraining or RL.
- Pitfalls: Default 0 (off).

