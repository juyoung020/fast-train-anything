# When both neighbors have k=0, turn the harmonic-mean 0/0 NaN into 0 with nan_to_num right after assembly (`harmonic-mean-nan-guard`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Handle the harmonic mean 0/0 NaN as 0 with nan_to_num right after assembly when both neighbors have k=0

## Cases

### [nasa/puma](../../analyses/nasa__puma.md)

- Evidence: [python/pumapy/physics_models/finite_volume/isotropic_conductivity.py · IsotropicConductivity.assemble_Amatrix (np.nan_to_num)](https://github.com/nasa/puma/blob/396ce1ad58db8dce65f693d42c576c43450fa7a0/python/pumapy/physics_models/finite_volume/isotropic_conductivity.py)
- Use in training: In sim assembly where 0/0 arises in coefficient averaging, put the NaN guard in one place.

