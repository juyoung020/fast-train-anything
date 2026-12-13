# Freeze variable categories as parameters, swapping values without rebuild (`freeze-variables-as-parameters`)

- Category: `warm-start-continuation`
- Bottleneck: `developer-time`, `recompilation`
- Repositories: 1

Also known as: Freeze variable categories as parameters - swap only values without reconstruction

## Cases

### [peterdsharpe/AeroSandbox](../../analyses/peterdsharpe__AeroSandbox.md)

- Evidence: [aerosandbox/optimization/opti.py · Opti(variable_categories_to_freeze, cache_filename, freeze_style="parameter")](https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/optimization/opti.py)
- Use in training: When fixing a subsystem and optimizing only the rest, change just the parameter values without rebuilding the graph.
- Pitfalls: freeze_style="float" is baked in as a constant and is not compatible with cache loading

