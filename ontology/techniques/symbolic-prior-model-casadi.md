# Generate continuous/discrete dynamics, Jacobians, and cost Hessians as functions from a CasADi symbolic model (`symbolic-prior-model-casadi`)

- Category: `codegen`
- Bottleneck: `developer-time`, `wallclock-eval-cost`
- Repositories: 1

## Cases

### [learnsyslab/safe-control-gym](../../analyses/learnsyslab__safe-control-gym.md)

- Evidence: [safe_control_gym/math_and_models/symbolic_systems.py · SymbolicModel.setup_model / setup_linearization](https://github.com/learnsyslab/safe-control-gym/blob/6b5391d014f36fdfa0f9d22d92c77387e5274308/safe_control_gym/math_and_models/symbolic_systems.py)
- Use in training: Use a symbolic copy of env dynamics to get exact, cheap gradients for MPC teachers, safety filters, and model-based RL.
- Pitfalls: PyBullet physics differs from the symbolic model (model error is part of the benchmark's intent)

```
self.fc_func = cs.Function('fc', [self.x_sym, self.u_sym], [self.x_dot], ['x', 'u'], ['f'])
self.fd_func = cs.integrator('fd', self.integration_algo, {...})
self.dfdx = cs.jacobian(self.x_dot, self.x_sym)
self.l_xx = cs.jacobian(self.l_x, self.x_sym)
```

