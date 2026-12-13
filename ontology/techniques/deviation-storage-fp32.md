# Store values as deviations from a reference to keep FP32 significant digits (f_q - w_q, T - T0) (`deviation-storage-fp32`)

- Category: `precision`
- Bottleneck: `numerical-drift`
- Repositories: 1

Also known as: Store values as deviations from a reference value to preserve FP32 significant digits (f_q - w_q, T - T0)

## Cases

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- Evidence: [crates/lbm-gpu/src/lbm.wgsl · header comment: h_q = f_q − w_q](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm-gpu/src/lbm.wgsl)
- Effect: claim: Within tolerances of 2e-5 for velocity field, 1e-6 for density and 5e-5 for wall force versus CPU f64; source: docs/manual/fluid/gpu.md; conditions: Margin over the 2-5e-6 measured on lavapipe
- Use in training: In GPU FP32 sims, storing state as deviations from equilibrium or initial values keeps precision without FP64 (the same family as relative-coordinates).
- Pitfalls: The small difference of two large values such as force (drag) has a larger relative error of 2e-5 to 6e-5.
- Pitfalls: Every rule must be rewritten in deviation form (the weight share is added by the host).

```
// Single precision, with every population stored as its deviation from the weight, h_q = f_q − w_q
// (Krüger et al. 2017, §13.3.4: the deviations are small, so f32 keeps their digits instead of
// the weight's): ρ = 1 + Σ h, momentum Σ h c (Σ w c = 0), and every rule below is written for h.
```

