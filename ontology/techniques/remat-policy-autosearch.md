# Binary-search per-tensor remat/offload/device settings with compiler memory estimates for the largest fitting batch with least recomputation (`remat-policy-autosearch`)

- Category: `memory-saving`
- Bottleneck: `activation-memory`, `developer-time`, `memory-capacity`
- Repositories: 1

Also known as: Binary-search a 'largest batch that fits + minimal recompute' policy by varying per-tensor remat/offload/device settings and estimating compiled memory

## Cases

### [AI-Hypercomputer/maxtext](../../analyses/AI-Hypercomputer__maxtext.md)

- Evidence: [.agents/skills/maxtext-remat-estimator/SKILL.md · remat_policy=custom <tensor>=remat|offload|device](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/.agents/skills/maxtext-remat-estimator/SKILL.md)
- Use in training: At the memory limit, search remat/host-offload combinations via compiled memory instead of hand-picking.
- Pitfalls: Full compile per probe - slow for large models.

