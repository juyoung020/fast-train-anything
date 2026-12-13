# Extrapolate post-stall high angle-of-attack coefficients with the Viterna method (`viterna-post-stall-extrapolation`)

- Category: `model-reduction`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Extrapolate post-stall large-angle-of-attack coefficients with the Viterna method

## Cases

### [viccuad/avian_fdm](../../analyses/viccuad__avian_fdm.md)

- Evidence: [src/components/aero_coeff/viterna.rs · viterna](https://github.com/viccuad/avian_fdm/blob/be5cd30eacc7de1976fc33e9c679df259b845c45/src/components/aero_coeff/viterna.rs)
- Use in training: For flight outside the table range (high angle of attack in air combat), reduce unrealistic regions of the training environment with physical extrapolation instead of clamping.

