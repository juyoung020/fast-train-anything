# In transient analysis extrapolate lagged terms (flux, viscosity) from the two previous steps under CN instead of nonlinear iteration (`lagged-term-extrapolation`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: In transient analysis, extrapolate lagged terms such as flux and viscosity from the previous two steps (for CN) and use them instead of nonlinear iteration

## Cases

### [mberto79/XCALibre.jl](../../analyses/mberto79__XCALibre.jl.md)

- Evidence: [src/Solve/Solve_2_lagged_terms.jl · LaggedTerms, extrapolate_lagged!](https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Solve/Solve_2_lagged_terms.jl)
- Use in training: Extrapolate nonlinear coefficients of implicit integration from previous steps to cut nonlinear iterations per step.
- Pitfalls: Euler keeps the previous-step value, CN uses dt-history-weighted extrapolation - the first step is initialized with evaluate()

