# Remove noise bias via total least squares (TLSQ) projection (`tlsq-denoising`)

- Category: `problem-structure`
- Bottleneck: `numerical-drift`
- Repositories: 1

Also known as: Remove noise bias with total least squares (TLSQ) projection

## Cases

### [PyDMD/PyDMD](../../analyses/PyDMD__PyDMD.md)

- Evidence: [pydmd/utils.py · compute_tlsq](https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/utils.py)
- Use in training: In system identification from noisy sensor trajectories, project X and Y onto a common subspace to reduce eigenvalue bias.

