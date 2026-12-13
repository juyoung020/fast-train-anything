# NSGA-II two-objective (mass, failure rate) Pareto search over a mixed-discrete architecture design space (`nsga2-pareto`)

- Category: `multi-objective`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Bi-objective (mass·failure rate) Pareto search over a mixed-discrete architecture design space with NSGA-II

## Cases

### [jbussemaker/GNC-SysML-v2-Demo](../../analyses/jbussemaker__GNC-SysML-v2-Demo.md)

- Evidence: [reference_optimization.py · optimize_reference (get_nsga2(pop_size=50), termination n_gen=20)](https://github.com/jbussemaker/GNC-SysML-v2-Demo/blob/c62af23ed2189337068b2210ba9a0bba9e2a58fb/reference_optimization.py)
- Use in training: Generate Pareto candidates with NSGA-II when picking multi-objective designs with discrete choices (reward weights, hardware configs) before training
- Pitfalls: SysML model evaluation (evaluator.py) loads and parses model files per evaluation, so each eval is expensive (estimated)

