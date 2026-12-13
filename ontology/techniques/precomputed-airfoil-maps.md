# Interpolate 2D airfoil aerodynamics from precomputed maps (viscous coupling) (`precomputed-airfoil-maps`)

- Category: `memory-layout`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Interpolate 2D airfoil aerodynamics from a precomputed map (viscous coupling)

## Cases

### [iff-gsc/LADAC](../../analyses/iff-gsc__LADAC.md)

- Evidence: [aerodynamics/vlm_wing/airfoil/wingAirfoilMapInterpCoeff.m · wingAirfoilMapInterpCoeff](https://github.com/iff-gsc/LADAC/blob/1a295a82ecdf70acfc296e959cc011cf12eedbf4/aerodynamics/vlm_wing/airfoil/wingAirfoilMapInterpCoeff.m)
- Use in training: Tabulate sectional aero and interpolate instead of running a panel method every sim step.
- Pitfalls: Steady analysis iterates until convergence (README)

