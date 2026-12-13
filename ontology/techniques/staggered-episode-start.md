# Staggered episode phases (`staggered-episode-start`)

- Category: `training-loop`
- Bottleneck: `load-imbalance`, `sample-efficiency`
- Repositories: 1

Also known as: Stagger episode start times by up to 256 steps so resets do not bunch up

## Cases

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- Evidence: [cuda_fdm/rl_env.py · RlEnv._staggered_warmup](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/rl_env.py)
- Use in training: Reduce simultaneous reset spikes and within-batch correlation.

