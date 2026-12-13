# Satisfy initial/boundary conditions exactly by output reparameterization (u0 + (1-e^{-(t-t0)})·N), removing condition losses (`hard-constraint-reparam`)

- Category: `problem-structure`
- Bottleneck: `ill-conditioning`, `sample-efficiency`
- Repositories: 1

Also known as: Satisfy initial and boundary conditions exactly via output reparameterization (u0 + (1-e^{-(t-t0)})·N) to remove condition losses

## Cases

### [NeuroDiffGym/neurodiffeq](../../analyses/NeuroDiffGym__neurodiffeq.md)

- Evidence: [neurodiffeq/conditions.py · IVP.enforce, DirichletBVP.enforce, IBVP1D.enforce](https://github.com/NeuroDiffGym/neurodiffeq/blob/df47923878f39377bd45922a0654f79849488452/neurodiffeq/conditions.py)
- Use in training: Build physical constraints (actuator limits, terminal conditions) into policy/value outputs structurally to remove penalty terms and tuning
- Pitfalls: Reparameterization is hard to design for complex shapes and irregular boundaries (IrregularBoundaryCondition is separate)

```
return u_0 + (1 - torch.exp(-t + self.t_0)) * output_tensor
return u_0 * (1 - t_tilde) + u_1 * t_tilde + (1 - torch.exp((1 - t_tilde) * t_tilde)) * output_tensor
```

