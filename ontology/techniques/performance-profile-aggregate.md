# Normalize per-workload time-to-target by ratio τ to the best submission and rank by area of the cumulative distribution ρ(τ) (`performance-profile-aggregate`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Normalize per-workload time to target by the ratio τ to the best submission and rank by the area under the cumulative distribution ρ(τ)

## Cases

### [mlcommons/algorithmic-efficiency](../../analyses/mlcommons__algorithmic-efficiency.md)

- Evidence: [scoring/performance_profile.py · compute_performance_profiles](https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/scoring/performance_profile.py), [scoring/performance_profile.py · get_workloads_time_to_target](https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/scoring/performance_profile.py)
- Use in training: When comparing training recipes across several environments and tasks, look at a performance profile ('how often is it close to the best') instead of a mean speed ratio.
- Pitfalls: Not reaching the target is τ=∞ - failing even one workload hurts (reflects robustness)

