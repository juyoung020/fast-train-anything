# Externalize the reward as a pure function of (achieved goal, desired goal) for batched relabeling (`vectorized-goal-reward-relabel`)

- Category: `training-loop`
- Bottleneck: `python-overhead`, `sample-efficiency`
- Repositories: 1

Also known as: Externalize the reward as a pure function of (achieved goal, desired goal) — batch relabeling

## Cases

### [Farama-Foundation/Gymnasium-Robotics](../../analyses/Farama-Foundation__Gymnasium-Robotics.md)

- Evidence: [gymnasium_robotics/core.py · GoalEnv.compute_reward](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/600a0b425b5a8df64927c88feb9f8b36d9bfeeb6/gymnasium_robotics/core.py), [gymnasium_robotics/envs/fetch/fetch_env.py · goal_distance (np.linalg.norm(..., axis=-1)) / compute_reward](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/600a0b425b5a8df64927c88feb9f8b36d9bfeeb6/gymnasium_robotics/envs/fetch/fetch_env.py)
- Use in training: In HER, swap goals for a whole replay batch and recompute rewards at once (no sim rerun)
- Pitfalls: env.step reward must equal compute_reward result (assert contract in core.py docstring)

```
def goal_distance(goal_a, goal_b):
    return np.linalg.norm(goal_a - goal_b, axis=-1)
...
return -(d > self.distance_threshold).astype(np.float32)
```

