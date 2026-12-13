# Noisiest first step via scheduler formula without a network evaluation (eps ~ x_T) (`analytical-first-denoise-step`)

- Category: `model-reduction`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: The noisiest first step uses the scheduler formula without a network evaluation (eps≈x_T)

## Cases

### [meco-group/campd](../../analyses/meco-group__campd.md)

- Evidence: [src/campd/models/diffusion/model.py · ContextTrajectoryDiffusionModel._analytical_first_step](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/models/diffusion/model.py)
- Use in training: In iterative-refinement inference, replace steps whose network output is effectively determined, like the first iteration, with an analytic formula to save one network evaluation.
- Pitfalls: It is a result-changing approximation, so it must be judged by validator (collision, feasibility) success rate

```
At the first (noisiest) timestep, the noisy input is a good
approximation of epsilon, so we skip the network prediction and
directly compute x_{t-1} using the scheduler formula.
```

