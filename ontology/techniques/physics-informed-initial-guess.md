# Iterative solver initial guess as linear temperature along load direction i/(len_x-1) (0 for periodic perturbation problems) (`physics-informed-initial-guess`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Initial value of the iterative solver as a linear temperature distribution i/(len_x-1) along the load direction (0 for periodic perturbation problems)

## Cases

### [nasa/puma](../../analyses/nasa__puma.md)

- Evidence: [python/pumapy/physics_models/finite_volume/isotropic_conductivity.py · IsotropicConductivity.initialize](https://github.com/nasa/puma/blob/396ce1ad58db8dce65f693d42c576c43450fa7a0/python/pumapy/physics_models/finite_volume/isotropic_conductivity.py)
- Use in training: Start iterative solves from an analytic approximation that satisfies the boundary conditions to cut iterations.

```
self.initial_guess[i, :, :] = i / (self.len_x - 1.)
```

