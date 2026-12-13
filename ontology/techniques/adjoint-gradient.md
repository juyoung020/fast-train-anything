# Shape/operating-variable gradients via discrete adjoint, checked against complex-step (`adjoint-gradient`)

- Category: `differentiation`
- Bottleneck: `algorithmic-complexity`, `wallclock-eval-cost`
- Repositories: 2

Also known as: Discrete adjoint gradients at a cost independent of the number of design variables / Gradients for geometry and operating variables via discrete adjoint, checked against complex-step results

## Cases

### [OpenVSP/OpenVSP](../../analyses/OpenVSP__OpenVSP.md)

- Evidence: [src/vsp_aero/Solver/AdjointGradient.C · ADJOINT_GRADIENT](https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/Solver/AdjointGradient.C), [src/vsp_aero/TestCases/Rotor/TestResults/compare.complex.gnuplot · prop.gradient vs prop.complex.gradient](https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/TestCases/Rotor/TestResults/compare.complex.gnuplot)
- Use in training: In aerodynamic optimization with many design variables, get gradients at a cost independent of the variable count.
- Pitfalls: The adjoint GMRES also has its own convergence factor (AdjointGMRESConvergenceFactor_)

### [mdolab/dafoam](../../analyses/mdolab__dafoam.md)

- Evidence: [src/adjoint/DASolver/DASolver.C · calcdRdWT, adjoint KSP solve](https://github.com/mdolab/dafoam/blob/0f9cd395cf822b5b2f03de26f21fbb488d1aea18/src/adjoint/DASolver/DASolver.C)
- Use in training: For design optimization with thousands of shape/control parameters, get the full gradient with one adjoint instead of finite differences and pass it to SNOPT/IPOPT-type optimizers.

