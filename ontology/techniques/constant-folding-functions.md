# Replace constant-argument ops in XML function trees with constants at load time + value cache (`constant-folding-functions`)

- Category: `codegen`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Replace constant-argument ops in the XML function tree with constants at load time + value caching

## Cases

### [JSBSim-Team/jsbsim](../../analyses/JSBSim-Team__jsbsim.md)

- Evidence: [src/math/FGFunction.cpp · Optimize functions applied on constant parameters ... replacing them by their constant result / cacheValue](https://github.com/JSBSim-Team/jsbsim/blob/7a99f438711842fc86231ab6e3be37e184359b73/src/math/FGFunction.cpp)
- Use in training: When generating GPU code from data-driven models (tables, expression trees), pre-fold constant subexpressions to cut kernel ops

