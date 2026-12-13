# PPO objective separating behavior, proximal and current policies (for off-policy data) (`decoupled-ppo-objective`)

- Category: `training-loop`
- Bottleneck: `correctness-risk`, `sample-efficiency`
- Repositories: 1

Also known as: PPO objective separating behavior, proximal, and current policies (for off-policy data)

## Cases

### [areal-project/AReaL](../../analyses/areal-project__AReaL.md)

- Evidence: [docs/en/algorithms/async.md · Decoupled PPO Objective (use_decoupled_loss, recompute_logprobs)](https://github.com/areal-project/AReaL/blob/792554ffe7a50fbcde5c66ab843eeb46737fffd2/docs/en/algorithms/async.md)
- Use in training: Handle off-policy data from async/partial rollouts by splitting clipping reference (proximal policy) and IS correction (behavior policy)
- Pitfalls: recompute_logprobs=true required (log-probs recomputed by the training engine)
- Pitfalls: May conflict with newer algorithms like SAPO

