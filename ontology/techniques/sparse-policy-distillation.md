# Distill a trained neural policy into a sparse polynomial policy (interpretable, cheap inference) (`sparse-policy-distillation`)

- Category: `model-reduction`
- Bottleneck: `compute-bound`
- Repositories: 1

Also known as: Distill a trained neural-network policy into a sparse polynomial policy (interpretable, low-cost inference)

## Cases

### [nzolman/sindy-rl](../../analyses/nzolman__sindy-rl.md)

- Evidence: [sindy_rl/sparse_policy/cart.py · sparse policy fit](https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/sparse_policy/cart.py), [sindy_rl/policy.py · policy class](https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/policy.py)
- Use in training: Shrink the final policy to a polynomial of a few terms to lower embedded inference cost.

