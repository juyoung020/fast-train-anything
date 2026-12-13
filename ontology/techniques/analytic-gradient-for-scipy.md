# Supply analytic gradients of the SSE objective to scipy minimize (`analytic-gradient-for-scipy`)

- Category: `gradient-based`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Supply the analytic gradient of the SSE objective to scipy minimize

## Cases

### [nasa/SROMPy](../../analyses/nasa__SROMPy.md)

- Evidence: [SROMPy/optimize/Gradient.py · Gradient.evaluate](https://github.com/nasa/SROMPy/blob/23496163d4f7eae4a09491c93165f3843f73c8ea/SROMPy/optimize/Gradient.py), [SROMPy/optimize/Optimizer.py · scipy_gradient](https://github.com/nasa/SROMPy/blob/23496163d4f7eae4a09491c93165f3843f73c8ea/SROMPy/optimize/Optimizer.py)
- Use in training: Cut iteration counts with analytic gradients instead of finite differences.
- Pitfalls: The gradient is provided only for the SSE error

