# Use the same autocast for rollout inference and updates to avoid PPO ratio noise; TF32 by default (`same-autocast-rollout-update`)

- Category: `low-precision-training`
- Bottleneck: `correctness-risk`, `numerical-drift`
- Repositories: 1

Also known as: Use the same autocast for rollout inference and update to avoid PPO ratio noise; default is TF32

## Cases

### [Denys88/rl_games](../../analyses/Denys88__rl_games.md)

- Evidence: [rl_games/common/a2c_common.py · A2CBase.__init__ (amp_dtype = resolve_mixed_precision, comment "bf16 rounds the policy mean by up to 0.4 %")](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/common/a2c_common.py)
- Use in training: In mixed-precision PPO, always match the precision used for old logprobs with that for new logprobs
- Pitfalls: bf16 gives KL noise of 0.01-0.03 per update for small-σ continuous policies - off by default; fp16 is 8x more precise

```
# bf16 rounds the policy mean by up to 0.4 %, which at small sigma is a
# KL of 0.01-0.03 per update at any learning rate and noise in the PPO
# ratio. fp16 rounds 8x finer. Rollouts use the same autocast as the
# update, so both see the same policy.
```

