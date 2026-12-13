# Embed ODE, root finding, and interpolation as compute-graph nodes (`embed-solver-in-graph`)

- Category: `kernel-structure`
- Bottleneck: `launch-overhead`, `python-overhead`
- Repositories: 1

Also known as: Built-in ODE, root-finding and interpolation as computation-graph nodes

## Cases

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- Evidence: [src/archimedes/simulate/_odeint.py · integrator](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/simulate/_odeint.py), [src/archimedes/_core/_interpolant.py · interpolant](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_interpolant.py)
- Use in training: Make the whole simulation (integration + lookup tables) one compiled function and get parameter gradients with SUNDIALS sensitivities/AD
- Pitfalls: Interpolation tables are differentiable only with respect to inputs (not data values)

```
def integrator(func, method: str = "cvodes", atol: float = 1e-6, rtol: float = 1e-3, ...
# interpolant(..., method="linear" | "bspline"), AD only w.r.t. inputs
```

