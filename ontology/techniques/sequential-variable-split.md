# Choose between random trial sample locations with sequential weight optimization vs joint optimization (`sequential-variable-split`)

- Category: `problem-structure`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Sample locations by random trials with only probability weights optimized (sequential) vs joint optimization choice

## Cases

### [nasa/SROMPy](../../analyses/nasa__SROMPy.md)

- Evidence: [SROMPy/optimize/Optimizer.py · get_optimal_params(joint_opt=False, num_test_samples=500)](https://github.com/nasa/SROMPy/blob/23496163d4f7eae4a09491c93165f3843f73c8ea/SROMPy/optimize/Optimizer.py)
- Use in training: Fixing or sampling some variables and optimizing only the rest makes the problem smaller and closer to convex.

