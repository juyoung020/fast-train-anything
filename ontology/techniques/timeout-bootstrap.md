# On TimeLimit truncation bootstrap the return with the value of terminal_observation (`timeout-bootstrap`)

- Category: `training-loop`
- Bottleneck: `correctness-risk`, `sample-efficiency`
- Repositories: 1

Also known as: Bootstrap reward with the value of terminal_observation on TimeLimit truncation

## Cases

### [DLR-RM/stable-baselines3](../../analyses/DLR-RM__stable-baselines3.md)

- Evidence: [stable_baselines3/common/on_policy_algorithm.py · OnPolicyAlgorithm.collect_rollouts](https://github.com/DLR-RM/stable-baselines3/blob/928637704bac7a3334a82c5f01b5f022d514384c/stable_baselines3/common/on_policy_algorithm.py)
- Use in training: Avoid value estimation bias by not treating time truncation as termination.
- Pitfalls: Python loop + tensor conversion per env - slow at massive parallelism

```
and infos[idx].get("TimeLimit.truncated", False)
    terminal_obs = self.policy.obs_to_tensor(infos[idx]["terminal_observation"])[0]
    with th.no_grad():
        terminal_value = self.policy.predict_values(terminal_obs)[0]
    rewards[idx] += self.gamma * terminal_value
```

