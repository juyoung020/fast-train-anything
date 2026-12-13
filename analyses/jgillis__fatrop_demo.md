# jgillis/fatrop_demo

## Overview
A usage demo of FATROP (generalized Riccati + BLASFEO interior-point OCP solver) bundled by default with CasADi 3.6.7. It solves a bicycle-model time-optimal path (obstacle avoidance, N=20, RK4 with 4 sub-intervals) side by side with `ipopt_nlpsol.py` (Ipopt) and `fatrop_nlpsol.py`/`fatrop_opti.py` (FATROP). There are no speed numbers; the lesson is "how to write the problem so the structure-exploiting solver sees the structure".

## Speed claims
| Item | Value |
|---|---|
| None | No numbers in the README or code (video description) |

## Techniques
### 1. Stage-ordered variable layout (`stagewise-variable-ordering-for-structure-detection`)
- Bottleneck: viewed as a generic sparse NLP, the KKT factorization cannot exploit structure over the horizon.
- Location: `fatrop_nlpsol.py` loop: added to `x` in `X_k, T_k, U_k` order, `structure_detection="auto"`.
- The Ipopt version is bundled with `[T] + X + U`. Even for the same problem, FATROP needs stage ordering.
- Use in training: when generating demonstration data in bulk with an MPC teacher, use a structured solver + stage-ordered formulation.

### 2. Replicating global variables (`replicate-global-parameter-per-stage`)
- The final time T is made a variable at each stage and `T[k+1]-T[k]=0`. `T[k]/N` is passed to the dynamics function as dt.
```python
g.append(X[k+1]-F(X[k],U[k],T[k]/N))
g.append(T[k+1]-T[k])
```
- Pitfall: if one global variable couples with all stages, the banded structure breaks.

### 3. Equality marking (`explicit-equality-flags`), barrier initial value (`solver-warm-start`), JIT (`casadi-jit-helper-functions`)
- `options["equality"]`, `{"mu_init": 0.1}`, commented-out `jit` + `ccache gcc -O3`.

## Verification and measurement
- `debug_fatrop.py`: `debug_fatrop_{A,B,C,D,I,actual,errors}.mtx` produced by `debug=True` is overlaid with `plt.spy` to mark rows where detection failed.

## Anti-patterns
- Putting the Ipopt-style global T formulation into FATROP as is makes structure detection fail.

## Sources
- https://github.com/jgillis/fatrop_demo/blob/30a3bbb78bc451bc54b70c2b10a9917cf93afc50/fatrop_nlpsol.py
- https://github.com/jgillis/fatrop_demo/blob/30a3bbb78bc451bc54b70c2b10a9917cf93afc50/ipopt_nlpsol.py
- https://github.com/jgillis/fatrop_demo/blob/30a3bbb78bc451bc54b70c2b10a9917cf93afc50/debug_fatrop.py
