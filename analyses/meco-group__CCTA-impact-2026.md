# meco-group/CCTA-impact-2026

## Overview
Textbook of the CCTA 2026 "Numerical Optimization and MPC" workshop. From CasADi basics → MPC for the Arduino Alvik mobile robot (`alvik_mpc_tutorial`) → Furuta pendulum swing-up (`impact_tutorial`, Impact/rockit, FATROP vs acados). There are no performance numbers, but the practical rules of a receding-horizon MPC wrapper that runs in real time are well organized.

## Speed claims
None. `--benchmark` only prints the solve-time distribution per device.

## Techniques
### 1. Compile once + shifted warm start (`compile-ocp-once-to-function`, `shifted-warm-start-mpc`)
- Location: `alvik_mpc_tutorial/mpc.py` `MPCSolver`.
- The OCP is turned into a function with `to_function` (inputs: current state, goal, obstacles, initial guess), and on success the solution is shifted one step to become the next initial value.
```python
self._guess = (np.r_[vs[1:N], vs[N - 1]].reshape(1, N), ...)
# On failure: self._reset_guess(...)  — never warm start from a failed iterate
```
- Pitfall: `grid="control"` repeats the last column → the control is `grid="control-"`.
- Training: a pattern to use as is when putting an MPC opponent or teacher into rollouts.

### 2. Dynamically consistent cold start (`dynamically-consistent-cold-guess`)
- A straight-line-to-goal guess gives "0-iteration failures" near obstacles, while a stay-in-place guess converges in 13–49 iterations (measured in a code comment).

### 3. Tail-latency reporting (`tail-latency-budget-report`)
- 200 cycles, mean, median, p95, max + p95 ratio to the budget + number of abnormal states.

### 4. Release build, partial condensing
- `design5.py`: `set_cmake_build_type('Release')`, Ninja+clang. README Step 3 tells you to check the Debug→Release speed difference yourself.
- acados path: `PARTIAL_CONDENSING_HPIPM`, `qp_solver_cond_N=5`, N=25.

## Verification and measurement
- Comparison of FATROP and acados results (Step 5), 1000-sample closed-loop simulation (`simulate.py`).

## Anti-patterns
- Warm starting from a failed solution → cascading failures. Straight-line cold-start guess → failures near obstacles.

## Sources
- https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/alvik_mpc_tutorial/mpc.py
- https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/impact_tutorial/design5.py
- https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/impact_tutorial/README.md
