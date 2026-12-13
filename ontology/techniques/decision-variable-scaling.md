# Optimize in a dimensionless space with parameters divided by initial magnitudes (diff_step and bounds in the same space) (`decision-variable-scaling`)

- Category: `convergence-control`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 4

Also known as: Improve conditioning by scaling variables, constraints and objective / Normalize unknowns by reference values / Scale unknowns by the order of magnitude of the initial guess (10^ceil(log10|x0|))

## Cases

### [alphabench/aeroid](../../analyses/alphabench__aeroid.md)

- Evidence: [src/aeroid/estimation.py · identify (reference = np.maximum(np.abs(theta0), 1e-8); s0 = theta0 / reference)](https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/src/aeroid/estimation.py)
- Effect: claim: results match to rel 1e-4 even under x1000 reparameterization (scale-invariance check); source: README.md; conditions: Validated Accuracy table
- Use in training: In sim calibration and system identification, bring parameters differing by orders of magnitude to the same scale to stabilize least-squares convergence.
- Pitfalls: If an initial value is near 0, the reference drops to 1e-8 and can break scaling

```
reference = np.maximum(np.abs(theta0), 1e-8)
lower, upper = _scaled_bounds(names, bounds, reference)
s0 = np.clip(theta0 / reference, lower, upper)
options = {"method": "trf", "diff_step": 1e-4, "x_scale": 1.0}
```

### [leadsgroup/RCAIDE_LEADS](../../analyses/leadsgroup__RCAIDE_LEADS.md)

- Evidence: [RCAIDE/Library/Mission/Solver/converge.py · add_mission_variables](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Mission/Solver/converge.py)
- Use in training: Cheap fallback normalization when physical reference values are unknown
- Pitfalls: Initial value 0 gives scale 1; ignores sign and physical meaning

```
factor = np.ceil(np.log10(abs(initial_values)))
factor[np.isinf(factor)] = 0
scale  = 10 ** (factor)
```

### [mdolab/pyoptsparse](../../analyses/mdolab__pyoptsparse.md)

- Evidence: [pyoptsparse/pyOpt_optimization.py · addVar(scale=...), addConGroup(scale=...), scaleColumns/scaleRows](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_optimization.py)
- Use in training: When identifying physical parameters of very different magnitudes at once, scale them near 1 so SQP and interior-point converge fast.

### [turbo-sim/turboflow](../../analyses/turbo-sim__turboflow.md)

- Evidence: [turboflow/axial_turbine/performance_analysis.py · scale_values](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/axial_turbine/performance_analysis.py)
- Use in training: Scaling states and parameters to O(1) with physical reference values - dividing velocity by the spouting velocity and entropy by a range - stabilizes finite-difference steps and Newton convergence
- Pitfalls: Reference values change per boundary condition so they must be recomputed per operating point

```
v0 = np.sqrt(2 * (h0_in - h_isentropic))   # spouting velocity
scaled_variables[key] = val / v0 if to_normalized else val * v0
(val - s_min) / s_range
```

