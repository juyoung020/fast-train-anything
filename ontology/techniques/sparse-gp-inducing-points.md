# Inducing-point (FITC/VFE) sparse GP: O(n^3) to O(n m^2) (`sparse-gp-inducing-points`)

- Category: `model-reduction`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

Also known as: Sparse GP with inducing points (FITC/VFE), O(n^3) -> O(n m^2)

## Cases

### [SMTorg/smt](../../analyses/SMTorg__smt.md)

- Evidence: [smt/surrogate_models/sgp.py · SGP (inducing_method, n_inducing, FITC/VFE)](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/sgp.py)
- Use in training: When building a GP surrogate from thousands or more rollout samples, bound the cost with the inducing-point count m.

