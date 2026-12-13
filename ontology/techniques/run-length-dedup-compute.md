# Compute once per run when the same field point repeats in long runs, then expand (4096+ rays, mean run 64+) (`run-length-dedup-compute`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: If the same field point repeats in long contiguous runs, compute once per run and expand (at least 4096 rays, mean run at least 64)

## Cases

### [optiland/optiland](../../analyses/optiland__optiland.md)

- Evidence: [optiland/fields/field_types/_runs.py · FieldRuns.expand](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/fields/field_types/_runs.py)
- Use in training: If a batch has many duplicate inputs (same goal, same initial condition), compute only unique values and expand
- Pitfalls: The Torch path does not use it (the gradient summation order via repeated values would differ)

```
# The runs are found by the bits of the field coordinates, not by their values: -0.0 == 0.0,
# but the tangent of -0.0 is -0.0.
```

