# Solve only 6 unit right-hand sides and linearly combine per flight condition (`unit-rhs-superposition`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Solve only the 6 unit right-hand sides and linearly combine per flight condition

## Cases

### [techwinder/flow5](../../analyses/techwinder__flow5.md)

- Evidence: [flow5-lib/analysis3d/panelanalysis.cpp · PanelAnalysis::combineUnitRHS / makeUnitRHSVectors / backSubUnitRHS](https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/analysis3d/panelanalysis.cpp), [flow5-lib/analysis3d/planetask.cpp · PlaneTask::loop (angle-of-attack loop after one LUfactorize)](https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/analysis3d/planetask.cpp)
- Use in training: When using a linear aerodynamic model as an RL-environment coefficient table, storing the 6 unit solutions in advance yields loads with 6 dot products per step.
- Pitfalls: Holds only for linear potential problems - when the viscous loop (nonlinear) is on, re-solves iteratively

```
RHS[i]  = VInf.x  * m_uRHS[i] + VInf.y *m_vRHS[i] + VInf.z *m_wRHS[i];
RHS[i] += Omega.x * m_pRHS[i] + Omega.y*m_qRHS[i] + Omega.z*m_rRHS[i];
```

