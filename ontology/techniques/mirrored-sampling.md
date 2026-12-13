# Variance reduction via mirrored sampling (±z) (`mirrored-sampling`)

- Category: `gradient-free`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Variance reduction via mirrored samples (±z)

## Cases

### [CMA-ES/pycma](../../analyses/CMA-ES__pycma.md)

- Evidence: [cma/options_parameters.py · CMA_mirrors='popsize < 6', CMA_mirrormethod=2](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/options_parameters.py)
- Use in training: In OpenAI-ES-style policy search, symmetric perturbation pairs reduce gradient estimate variance at the same evaluation count.

