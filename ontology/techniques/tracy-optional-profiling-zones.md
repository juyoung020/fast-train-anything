# Optionally enable Tracy profiling zones to find hotspots without overhead (`tracy-optional-profiling-zones`)

- Category: `diagnose`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Tracy profiler zones via decorator, no-op if not installed

## Cases

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- Evidence: [third_party/reaf_sim/reaf/simulation/torch/_src/core/profile.py · profile.trace / profile.scope](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/reaf/simulation/torch/_src/core/profile.py)
- Use in training: Embed zero-cost profile zones in training loop stages that can stay always on.

