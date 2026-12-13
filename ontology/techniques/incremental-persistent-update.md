# Persistent solver interface pushes only added, removed or changed constraints/variables/params to the solver (per-check disable options) (`incremental-persistent-update`)

- Category: `warm-start-continuation`
- Bottleneck: `serialization`, `wallclock-eval-cost`
- Repositories: 1

Also known as: The persistent solver interface reflects only added, removed and changed constraints/variables/parameters to the solver (per-check off options)

## Cases

### [Pyomo/pyomo](../../analyses/Pyomo__pyomo.md)

- Evidence: [pyomo/contrib/appsi/base.py · UpdateConfig (check_for_new_or_removed_constraints, update_params, treat_fixed_vars_as_params)](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/contrib/appsi/base.py), [pyomo/contrib/appsi/README.md · Design Decisions (so that fixing variables does not change the constraint structure)](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/contrib/appsi/README.md), [pyomo/contrib/appsi/cmodel/src/nl_writer.cpp · C++ NL writer](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/contrib/appsi/cmodel/src/nl_writer.cpp)
- Use in training: For optimizations that change slightly each rollout (MPC, QP safety filter), update only parameters instead of rebuilding the model
- Pitfalls: Docs warn to turn checks off only when confident (update_params, etc.)

```
# Fixing variables does not change the structure of a constraint (linear, quadratic, etc.)
# Making this decision means we do not need to update constraints when variables become fixed.
```

