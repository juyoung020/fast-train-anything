# Convert linear structural systems to state space and integrate with lsim (exact discrete solution) (`linear-state-space-exact-sim`)

- Category: `algo-selection`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Convert a linear structural system to state space and integrate with lsim (exact discrete solution)

## Cases

### [sandialabs/sdynpy](../../analyses/sandialabs__sdynpy.md)

- Evidence: [src/sdynpy/core/sdynpy_system.py · System.time_integrate](https://github.com/sandialabs/sdynpy/blob/6239a0a541380df4074d2b715bf8a33516d6e1ce/src/sdynpy/core/sdynpy_system.py)
- Use in training: For linear (or linearized) dynamics, integrate exactly at fixed dt with the state-transition matrix to remove ODE-integrator iterations.
- Pitfalls: Input is assumed linearly interpolated between samples - for undersampled cases an initially oversampled load is recommended over integration_oversample (docstring)

```
A, B, C, D = self.to_state_space(responses, references, False, extra_outputs=extra_outputs)
times_out, time_response, x_out = lsim(StateSpace(A, B, C, D), forces.T, times, initial_state)
```

