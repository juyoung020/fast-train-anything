# Compute VLM aerodynamic influence matrix (AIC) once at init; sideslip added linearly from a ±1° finite-difference correction (`precomputed-aic-linear-correction`)

- Category: `model-reduction`
- Bottleneck: `algorithmic-complexity`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Compute the VLM influence coefficient matrix (AIC) once at init and add sideslip as a linear ±1° finite-difference correction

## Cases

### [iff-gsc/LADAC](../../analyses/iff-gsc__LADAC.md)

- Evidence: [aerodynamics/vlm_wing/interim_results/wingSetInterimResults.m · wingSetInterimResults (AIC_b, AIC_t, Delta_AIC_b_pos/neg, beta_infl=deg2rad(1))](https://github.com/iff-gsc/LADAC/blob/1a295a82ecdf70acfc296e959cc011cf12eedbf4/aerodynamics/vlm_wing/interim_results/wingSetInterimResults.m), [aerodynamics/vlm_wing/state/wingSetAeroState.m · AIC_b = AIC_b + Delta_AIC_b_pos * abs(beta_rot) / beta_infl](https://github.com/iff-gsc/LADAC/blob/1a295a82ecdf70acfc296e959cc011cf12eedbf4/aerodynamics/vlm_wing/state/wingSetAeroState.m)
- Use in training: In flight RL env aero models, precompute heavy influence coefficients and add state dependence as low-order corrections so step cost is a matrix-vector product.
- Pitfalls: 'Online update of AIC currently not supported' — AIC cannot be recomputed on shape change (large aeroelastic deformation)
- Pitfalls: Sideslip dependence approximated as first-order linear — error at large beta (estimated)
- Pitfalls: Wake fixed at n_trail=1, straight line 8× wingspan

```
[AIC_b_beta,AIC_t_beta] = wingGetAicMach( wing, wake, Ma, interim_results.beta_infl );
[AIC_b,AIC_t,AIC_Trefftz] = wingGetAicMach( wing, wake, Ma, 0 );
Delta_AIC_b_pos = AIC_b_beta - AIC_b;
```

