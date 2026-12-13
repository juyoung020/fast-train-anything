# Matrix-free products via interaction lists + block (MATCON)/Jacobi preconditioned GMRES, loose residual reduction (0.1) (`matrix-free-preconditioned-gmres`)

- Category: `linear-algebra`
- Bottleneck: `iteration-count`, `memory-capacity`
- Repositories: 1

Also known as: Compute products from the interaction list without forming the influence matrix + block (MATCON)/Jacobi preconditioned GMRES, loose residual reduction (0.1)

## Cases

### [OpenVSP/OpenVSP](../../analyses/OpenVSP__OpenVSP.md)

- Evidence: [src/vsp_aero/Solver/VSP_Solver.C · VSP_SOLVER::GMRES_Solver, DoForwardSolvePrecondition (JACOBI / MATCON)](https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/Solver/VSP_Solver.C), [src/vsp_aero/Solver/MatPrecon.C · MATPRECON](https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/Solver/MatPrecon.C)
- Use in training: In solves with an outer iteration (implicit integration, MPC), cut the inner linear solve loosely to reduce total time (inexact-Newton style).
- Pitfalls: With an outer nonlinear (wake) iteration, one order of magnitude is enough for the inner linear solve - tight if there are 0 wake iterations

```
ResRed = 0.1;   // reduce the residual by only 1 order of magnitude per wake iteration
if ( GMRESTightConvergence_ ) ResRed = 0.001;
GMRES_Solver(NumEq+1, 3, 500, 1, Delta_, Residual_, ResMax, ResRed, ResFin, Iters);
```

