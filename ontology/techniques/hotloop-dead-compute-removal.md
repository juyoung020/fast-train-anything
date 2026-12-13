# Remove computation unused in rollout + contract test (`hotloop-dead-compute-removal`)

- Category: `training-loop`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Remove computations unused in the hot loop, with contract tests ensuring results do not change

## Cases

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- Evidence: [cuda_fdm/tests/hotloop_val.py · hotloop contract](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/tests/hotloop_val.py)
- Use in training: Guard with fixed tests that observations/rewards stay the same after speed cleanups.

