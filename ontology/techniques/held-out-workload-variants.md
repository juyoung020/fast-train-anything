# Randomly drawn hidden workload variants after submission (structure, normalization changes) prevent overfitting tuning to the benchmark (`held-out-workload-variants`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Hidden workload variants (structure and normalization changes) drawn at random after submission prevent benchmark-overfit tuning

## Cases

### [mlcommons/algorithmic-efficiency](../../analyses/mlcommons__algorithmic-efficiency.md)

- Evidence: [scoring/algoperf_v05/generate_held_out_workloads.py · main](https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/scoring/algoperf_v05/generate_held_out_workloads.py), [scoring/performance_profile.py · variant_criteria_filter](https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/scoring/performance_profile.py)
- Use in training: Check with hidden variant environments that a training-speedup technique is not tuned to a single environment.

