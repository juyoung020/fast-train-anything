# OpenMDAO/OpenMDAO — multidisciplinary design optimization framework (relevance: partial)

## Overview
Builds a component graph and combines each component's analytic partial derivatives with a unified derivative equation to produce total derivatives. No speed numbers.

## Techniques
1. **Automatic sparsity detection and coloring** (`openmdao/utils/coloring.py`): builds 3 full Jacobians with random perturbations (1e-9) and judges zeros with tol=1e-25 to get the sparsity pattern. With that pattern, coloring is done forward, reverse and bidirectional (MNCO). If the number of solves does not drop by 5 % or more, coloring is turned off (`_pct_improvement_good`). Pitfall: a zero that appears by chance at a random point can be mistaken for a structural zero. This is mitigated with a tol sweep option.
2. **Relevance pruning** (`openmdao/utils/relevance.py`): systems unrelated to the current derivative seeds (design variables → responses) are determined by graph reachability and removed from the linear solve. Results are cached under a (model, wrt, of) key.
3. **Automatic jit of JAX components** (`jax_utils.py`): analyzes the compute source as an AST, extracts static self attributes and passes them as jit static arguments, and replaces np with jnp. Operations that need static arguments, such as reshape, are excluded.

## Verification
- Compares analytic partial derivatives with FD or complex-step results using `check_partials` and `check_totals`.

## Use in training
- For Jacobians of system identification or differentiable simulation, automatically detect sparsity and color to reduce the number of passes. Turn it off if the gain is small.
- In multi-output models, skip sub-computations unrelated to the gradient.
- Separate environment settings automatically as static to prevent recompilation.

## Sources
- https://github.com/OpenMDAO/OpenMDAO/blob/3cd7292f29081a26a671665c567658deaf98a5ed/openmdao/utils/coloring.py
- https://github.com/OpenMDAO/OpenMDAO/blob/3cd7292f29081a26a671665c567658deaf98a5ed/openmdao/utils/relevance.py
- https://github.com/OpenMDAO/OpenMDAO/blob/3cd7292f29081a26a671665c567658deaf98a5ed/openmdao/utils/jax_utils.py
