# dry_run dumps only workload (occupied cells, ray count) for algorithm A/B (`dry-run-workload-dump`)

- Category: `diagnose`
- Bottleneck: `developer-time`
- Repositories: 1

Also known as: Dump only the workload (occupied cells and ray count) with dry_run to A/B algorithms

## Cases

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- Evidence: [benchmarks/occupancy_ab.py · sim_radar(..., dry_run=True, log_path=...)](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/occupancy_ab.py)
- Use in training: Compare the cost of alternative algorithms in advance by workload counts alone, with no C++ changes
- Pitfalls: Before trusting plan B's numbers, first check the Python reproduction formula against plan A's actual total (file docstring)

