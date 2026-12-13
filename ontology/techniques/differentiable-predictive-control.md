# Train constrained MPC offline as policy net + differentiable model rollout + penalty loss (DPC) (`differentiable-predictive-control`)

- Category: `model-reduction`
- Bottleneck: `tail-latency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Train constrained MPC offline as a policy network + differentiable-model rollout + penalty loss (DPC)

## Cases

### [pnnl/neuromancer](../../analyses/pnnl__neuromancer.md)

- Evidence: [src/neuromancer/system.py · System.forward](https://github.com/pnnl/neuromancer/blob/3f71d76088711e181624d01d3063af38c5565260/src/neuromancer/system.py), [src/neuromancer/loss.py · PenaltyLoss](https://github.com/pnnl/neuromancer/blob/3f71d76088711e181624d01d3063af38c5565260/src/neuromancer/loss.py)
- Use in training: Replace online MPC solves with one learned-policy inference to cut real-time and large-rollout cost.
- Pitfalls: Constraints are penalties so there is no hard guarantee - use projection (GradientProjection) or a safety filter together

