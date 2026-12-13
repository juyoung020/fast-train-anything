# Before external aero analysis (XFOIL/MSES) reject invalid shapes via self-intersection, min curvature radius, max thickness, local thickness, min area and containment checks (`cheap-feasibility-precheck`)

- Category: `preprocessing-reduction`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 2

Also known as: Filter out invalid shapes before external aerodynamic analysis (XFOIL/MSES) with checks for self-intersection, minimum curvature radius, maximum thickness, thickness at specific points, minimum area and contained points, skipping expensive evaluations / Reject invalid designs via geometry-constraint checks before expensive analysis, retry with reduced step

## Cases

### [jxjo/Xoptfoil2](../../analyses/jxjo__Xoptfoil2.md)

- Evidence: [src/fortran/particle_swarm.f90 · eval_design_is_valid, max_retries=3, speed_reduction *= 0.8](https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/particle_swarm.f90)
- Use in training: First filter physically impossible search candidates with cheap checks, and on failure resample with a smaller perturbation.
- Pitfalls: If still invalid after the retry limit, proceed anyway (penalty objective)

### [mlau154/pymead](../../analyses/mlau154__pymead.md)

- Evidence: [pymead/optimization/pop_chrom.py · Chromosome.chk_self_intersection / chk_min_radius / chk_max_thickness / check_thickness_at_points / check_min_area / check_contains_points](https://github.com/mlau154/pymead/blob/8036bd3e3a88a9a0d8104a2aec1fa474fd8a0f56/pymead/optimization/pop_chrom.py), [pymead/optimization/pop_chrom.py · Population.eval_chromosome_fitness (returns immediately if valid_geometry is False)](https://github.com/mlau154/pymead/blob/8036bd3e3a88a9a0d8104a2aec1fa474fd8a0f56/pymead/optimization/pop_chrom.py)
- Use in training: Before expensive sim evaluation (rollout, CFD), filter candidates with cheap validity checks (instant constraint, NaN and collision judgments) to save evaluation budget
- Pitfalls: Invalid individuals are left with fitness None, so more offspring must be generated to fill the population

```
if chromosome.evaluate_geometric_constraints:
    if not chromosome.valid_geometry:
        ...
        return chromosome
```

