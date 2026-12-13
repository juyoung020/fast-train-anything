# c4dynamics/c4dynamics

commit `fcfc9646cad38d8c9621b0f8094847475f33a730` · MIT · Python · relevance: partial

## Overview
A Python framework for state-space modeling and GNC algorithm development. `state` classes (datapoint, rigidbody, quatbody), RK4 integration (`eqm/integrate.py` int3/int6), Kalman and EKF, seeker and radar sensors, quadcopter PID. An educational structure that runs one entity at a time in Python.

## Speed claims
None.

## Techniques
### Precomputing the steady-state Kalman gain (steady-state-gain-precompute, new technique)
`c4dynamics/filters/kalman.py`:
```python
if steadystate:
    self.P = solve_discrete_are(self.F.T, self.H.T, self.Q, self.R)
    self._Kinf = self.P @ self.H.T @ np.linalg.inv(self.H @ self.P @ self.H.T + self.R)
```
For a time-invariant system, the per-step covariance propagation and S inverse are replaced by a single fixed-gain multiplication. Usable as is for RL environment observation filters.

## Verification
docstring doctest(`# doctest: +IGNORE_OUTPUT`).

## Anti-patterns
- `state.store()` does `self._data.append([t] + self.X.tolist())` every step and `__setattr__` writes to `_X[idx]` per variable → cannot batch, Python overhead dominates.
- Integration is a per-entity function call. For many entities and RL rollouts, it must be changed to SoA arrays + vectorized integration.

## Sources
- https://github.com/c4dynamics/c4dynamics/blob/fcfc9646cad38d8c9621b0f8094847475f33a730/c4dynamics/filters/kalman.py
- https://github.com/c4dynamics/c4dynamics/blob/fcfc9646cad38d8c9621b0f8094847475f33a730/c4dynamics/states/state.py
- https://github.com/c4dynamics/c4dynamics/blob/fcfc9646cad38d8c9621b0f8094847475f33a730/c4dynamics/eqm/integrate.py
