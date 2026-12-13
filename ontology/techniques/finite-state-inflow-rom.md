# Replace wake computation with a finite-state dynamic inflow model (Huang-Peters), a few-state ODE (`finite-state-inflow-rom`)

- Category: `model-reduction`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Replace the wake computation with a few-state ODE using finite-state dynamic inflow (Huang-Peters)

## Cases

### [PsuAeroacoustics/OpenCOPTER](../../analyses/PsuAeroacoustics__OpenCOPTER.md)

- Evidence: [source/opencopter/inflow/huangpeters/system.d · Precompute L^-1·M and QS matrices with LAPACKE_dgetrf / cblas_dgemm, simple_harmonic_solution](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/inflow/huangpeters/system.d), [source/opencopter/inflow/huangpeters/package.d · HuangPetersInflowT](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/inflow/huangpeters/package.d)
- Use in training: Using finite-state ODE inflow for rotors instead of a free wake lets a multirotor sim for RL run faster than real time (inferred).
- Pitfalls: Matrices must be recomputed when flight conditions (advance ratio, wake skew) change

