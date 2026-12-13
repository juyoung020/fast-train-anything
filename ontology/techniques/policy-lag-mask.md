# Exclude samples from stale policy versions from the loss via a valids mask + V-trace correction (`policy-lag-mask`)

- Category: `training-loop`
- Bottleneck: `correctness-risk`, `sample-efficiency`
- Repositories: 1

Also known as: Exclude stale policy-version samples from the loss via a valids mask + V-trace correction

## Cases

### [alex-petrenko/sample-factory](../../analyses/alex-petrenko__sample-factory.md)

- Evidence: [sample_factory/algo/learning/learner.py · Learner (valids & (curr_policy_version - buff["policy_version"] < max_policy_lag)), _calculate_losses (with_vtrace)](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/learning/learner.py)
- Use in training: With async collection, record the policy version in samples and mask by a lag cap
- Pitfalls: When replacing the policy (PBT load), bump train_step by max_policy_lag+1 to invalidate all existing batches

```
buff["valids"][:, :-1] = valids & (curr_policy_version - buff["policy_version"] < self.cfg.max_policy_lag)
vtrace_rho = torch.min(rho_hat, ratios_cpu)
next_vs = curr_values + delta_s + not_done_gamma * curr_vtrace_c * (next_vs - next_values)
```

