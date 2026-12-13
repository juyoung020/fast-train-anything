# Refresh expensive preconditioners (matrix inverse roots, eigendecomposition) only every N steps, grafting before start (`amortized-preconditioner-refresh`)

- Category: `optimizer-design`
- Bottleneck: `algorithmic-complexity`, `compute-bound`
- Repositories: 1

Also known as: Update expensive preconditioners (matrix inverse roots, eigendecomposition) only every N steps, using the grafting method before start

## Cases

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- Evidence: [distributed_shampoo/distributed_shampoo.py · DistributedShampoo (precondition_frequency, start_preconditioning_step)](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/distributed_shampoo.py), [distributed_shampoo/README.md · Step-by-Step Guide 2-3](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/README.md)
- Use in training: With second-order/matrix optimizers, amortize preconditioner compute relative to forward/backward cost.
- Pitfalls: README: start at 1 and increase, usually hundreds to thousands. start_preconditioning_step >= precondition_frequency (-1 if frequency=1)
- Pitfalls: Longer update intervals still leave the per-step cost of 'applying' the preconditioner — diminishing returns if that is the bottleneck

