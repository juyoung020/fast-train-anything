# Jacobi preconditioning with inverse diagonal (0 mapped to 1): diags on the assembled path, elementwise product on the matrix-free path (`jacobi-preconditioner`)

- Category: `linear-algebra`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Diagonal-inverse (0 becomes 1) Jacobi preconditioning - diags for the assembled path, element-wise product for the matrix-free path

## Cases

### [nasa/puma](../../analyses/nasa__puma.md)

- Evidence: [python/pumapy/physics_models/finite_volume/isotropic_conductivity.py · IsotropicConductivity.assemble_Amatrix](https://github.com/nasa/puma/blob/396ce1ad58db8dce65f693d42c576c43450fa7a0/python/pumapy/physics_models/finite_volume/isotropic_conductivity.py)
- Use in training: The cheapest preconditioner for diffusion problems with large coefficient contrast.
- Pitfalls: Zero-conductivity cells have diagonal 0 -> changed to 1 to avoid division

