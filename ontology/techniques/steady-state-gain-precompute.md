# Solve the DARE once for the steady-state Kalman gain and use it as a fixed gain (`steady-state-gain-precompute`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Solve the steady-state Kalman gain once via DARE and use it as a fixed gain

## Cases

### [c4dynamics/c4dynamics](../../analyses/c4dynamics__c4dynamics.md)

- Evidence: [c4dynamics/filters/kalman.py · kalman.__init__ (steadystate, solve_discrete_are, _Kinf)](https://github.com/c4dynamics/c4dynamics/blob/fcfc9646cad38d8c9621b0f8094847475f33a730/c4dynamics/filters/kalman.py)
- Use in training: When embedding an observation filter (Kalman) in an RL env, if time-invariant, replace per-step covariance propagation and inversion with a single fixed-gain multiply
- Pitfalls: Valid only for time-invariant F, H, Q, R; gives up optimality during the initial transient

```
if steadystate:
    self.P = solve_discrete_are(self.F.T, self.H.T, self.Q, self.R)
    self._Kinf = self.P @ self.H.T @ np.linalg.inv(self.H @ self.P @ self.H.T + self.R)
```

