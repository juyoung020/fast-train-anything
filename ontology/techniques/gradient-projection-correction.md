# After inference, a few projection correction steps along the gradient of constraint-violation energy (`gradient-projection-correction`)

- Category: `convergence-control`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Projection-correct for a few steps using the gradient of the constraint-violation energy after inference

## Cases

### [pnnl/neuromancer](../../analyses/pnnl__neuromancer.md)

- Evidence: [src/neuromancer/modules/solvers.py · GradientProjection](https://github.com/pnnl/neuromancer/blob/3f71d76088711e181624d01d3063af38c5565260/src/neuromancer/modules/solvers.py)
- Use in training: Reduce policy-output constraint violations with a cheap few-step correction (a post-processing safety filter).
- Pitfalls: num_steps and step_size are fixed - no convergence guarantee

